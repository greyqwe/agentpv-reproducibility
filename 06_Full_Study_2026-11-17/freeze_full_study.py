"""Generate or verify the independent, preregistered 36-case full-study freeze."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile

import numpy as np

from study_protocol import FIXTURES, PROJECT, canonical, read_json, require_budget, sha256
from cloud.rag_agent import build_retrieval_query
from cloud.tools import AgentTools
from common.constants import CLASS_MAPPING, FEATURE_COLUMNS
from common.evidence import EvidenceSnapshot
from data.generate_phase2_design_v2 import (
    LENGTH, ONSETS, PREEXISTING, RECOVERIES, _apply_design, _baseline, _profile,
)
from edge.inference import EdgeInferenceEngine


SEED_BASE = 2026111700
VARIANTS_PER_CLASS = 3
WINDOW_SIZE = 50
VERSION = 'agentpv-full-study-2026-11-v1'
OBSERVATION_START = datetime(2026, 11, 17, tzinfo=timezone.utc)
SNAPSHOT_TIME = (OBSERVATION_START + timedelta(minutes=5 * WINDOW_SIZE)).isoformat()
MODEL = PROJECT / 'models' / 'phase2_design_v2_model.onnx'
SCALER = MODEL.with_suffix('.scaler.json')
ARCHIVES = ('phase2_candidates', 'phase2_design_v2')
EDGE_EVIDENCE_KEYS = {
    'event_id', 'timestamp', 'system_id', 'system_type', 'fault_class', 'severity', 'confidence',
    'sensor_snapshot', 'sensor_units', 'feature_order', 'window_size', 'model_backend',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_design(budget):
    design = budget['fixture_design']
    expected = {'scenario_count': len(CLASS_MAPPING) * VARIANTS_PER_CLASS, 'class_count': len(CLASS_MAPPING),
                'scenarios_per_class': VARIANTS_PER_CLASS, 'seed_base': SEED_BASE,
                'episode_length': LENGTH, 'window_length': WINDOW_SIZE}
    require(all(design[key] == value for key, value in expected.items()), 'Freezer constants differ from the locked budget')


def retrieval_query(edge, domain):
    require(edge['feature_order'] == list(FEATURE_COLUMNS)
            and set(edge['sensor_snapshot']) == set(FEATURE_COLUMNS), 'Edge feature order differs from the design')
    # The original query uses key order. Restore the model's order after canonical JSON has sorted the keys.
    ordered_snapshot = {key: edge['sensor_snapshot'][key] for key in edge['feature_order']}
    return build_retrieval_query({**edge, 'sensor_snapshot': ordered_snapshot}, domain)


def case_identity(class_id, variant):
    seed = SEED_BASE + class_id * 100 + variant
    opaque = sha256(f'{VERSION}/{seed}'.encode('utf-8'))[:16]
    return seed, f'fs-{opaque}', f'device-{opaque}'


def numeric_steps(rows):
    values = np.array([[row[key] for key in FEATURE_COLUMNS] for row in rows], dtype='<f4')
    require(values.ndim == 2 and values.shape[1] == len(FEATURE_COLUMNS)
            and np.isfinite(values).all(), 'Invalid sensor array')
    return values


def sensor_hash(values):
    # Hash exactly the float32 sensor values used by the edge classifier. Timestamps and IDs cannot hide duplicates.
    return sha256(values.tobytes())


def historical_signatures():
    seeds, episode_ids, device_ids, window_hashes = set(), set(), set(), set()
    count = 0
    for archive in ARCHIVES:
        folder = PROJECT / 'data' / archive
        source = read_json(folder / 'manifest.json')
        for entry in source['episodes']:
            episode = read_json(folder / entry['split'] / f"{entry['episode_id']}.json")
            rows = numeric_steps(episode['steps'])
            if 'generator_seed' in episode:
                seeds.add(episode['generator_seed'])
            episode_ids.add(episode['episode_id'])
            device_ids.add(episode['device_id'])
            window_hashes.update(sensor_hash(rows[i:i + WINDOW_SIZE])
                                 for i in range(len(rows) - WINDOW_SIZE + 1))
            count += 1
    return seeds, episode_ids, device_ids, window_hashes, count


def make_episode(class_id, variant):
    seed, case_id, device_id = case_identity(class_id, variant)
    label = CLASS_MAPPING[class_id]
    domain = 'PV' if label.startswith('PV_') else 'BESS'
    values = _baseline(domain, np.random.default_rng(seed))
    _apply_design(class_id, values, _profile(class_id))
    onset = ONSETS.get(class_id)
    start = onset - 10 if onset is not None else 45
    # Align all 50-step input windows to the same clock so class-specific episode offsets do not label inputs.
    first = OBSERVATION_START - timedelta(minutes=5 * start)
    steps = []
    for index in range(LENGTH):
        row = {feature: float(values[feature][index]) for feature in FEATURE_COLUMNS}
        row.update(timestamp=(first + timedelta(minutes=5 * index)).isoformat(), step=index)
        steps.append(row)
    return {
        'schema_version': '1.0', 'dataset_version': VERSION, 'episode_id': case_id, 'device_id': device_id,
        'split': 'full_study', 'class_id': class_id, 'fault_class': label, 'system_type': domain,
        'variant': variant, 'generator_seed': seed, 'length': LENGTH, 'sample_interval_minutes': 5,
        'fault_onset_step': onset, 'preexisting_fault': class_id in PREEXISTING,
        'pilot_window_start': start, 'pilot_window_end_exclusive': start + WINDOW_SIZE,
        'pilot_window_basis': 'onset_minus_10_to_plus_39' if onset is not None else 'full_episode_steps_45_to_94_no_onset',
        'recovery_start_step': 100 if class_id in RECOVERIES else None,
        'recovery_duration_steps': RECOVERIES.get(class_id), 'recovery_in_primary_pilot': False,
        'steps': steps,
    }


def create_fixture(episode, episode_hash, engine, tools, budget, budget_hash, model_hash, scaler_hash):
    start, end = episode['pilot_window_start'], episode['pilot_window_end_exclusive']
    domain = episode['system_type']
    window = [{**row, 'system_id': episode['device_id'], 'system_type': domain}
              for row in episode['steps'][start:end]]
    alert = engine.predict_window(window)
    edge = {key: alert[key] for key in sorted(EDGE_EVIDENCE_KEYS)}
    query = retrieval_query(edge, domain)
    retrieval = budget['retrieval_protocol']
    passages = tools.retrieve_knowledge(query, top_k=retrieval['retrieved_passage_cap'], domain=domain,
                                        min_score=retrieval['minimum_raw_tfidf_cosine_score'])
    snapshot = EvidenceSnapshot.from_parts(
        event_id=edge['event_id'], sensor_window=alert['sensor_window'], edge_prediction=edge,
        alert_history=[], retrieved_passages=passages, created_at=SNAPSHOT_TIME,
    )
    return {
        'schema_version': '1.0', 'fixture_status': 'fixture_frozen', 'case_id': episode['episode_id'],
        'class_id': episode['class_id'], 'fault_class': episode['fault_class'], 'system_type': domain,
        'source_dataset_version': VERSION, 'source_episode_hash': episode_hash,
        'pilot_window_start': start, 'pilot_window_end_exclusive': end,
        'fault_onset_step': episode['fault_onset_step'], 'pilot_window_basis': episode['pilot_window_basis'],
        'recovery_start_step': episode['recovery_start_step'], 'recovery_in_primary_pilot': False,
        'sensor_window': alert['sensor_window'], 'edge_prediction': edge, 'alert_history': [],
        'retrieval_query': query, 'retrieval_results': passages, 'evidence_ids': list(snapshot.allowed_evidence_ids),
        'evidence_snapshot': snapshot.to_dict(), 'generation_budget': budget, 'generation_budget_sha256': budget_hash,
        'edge_model_sha256': model_hash, 'edge_scaler_sha256': scaler_hash,
    }


def verify(frozen_dir=FIXTURES):
    budget, budget_hash = require_budget()
    require_design(budget)
    manifest = read_json(frozen_dir / 'manifest.json')
    require(manifest['manifest_hash'] == sha256(canonical({k: v for k, v in manifest.items() if k != 'manifest_hash'})),
            'Manifest hash mismatch')
    model_hash, scaler_hash = sha256(MODEL.read_bytes()), sha256(SCALER.read_bytes())
    require(manifest['generation_budget_sha256'] == budget_hash
            and manifest['edge_model_sha256'] == model_hash and manifest['edge_scaler_sha256'] == scaler_hash
            and manifest['fixture_status'] == 'fixture_frozen' and manifest['source_dataset_version'] == VERSION,
            'Freeze metadata mismatch')
    entries = manifest['fixtures']
    expected = {case_identity(c, v)[1]: (c, v) for c in CLASS_MAPPING for v in range(VARIANTS_PER_CLASS)}
    require(len(entries) == len(expected) == 36 and {entry['case_id'] for entry in entries} == expected.keys(),
            'Expected exactly three independent fixtures per class')
    require({p.name for p in frozen_dir.glob('*.json')} == {'manifest.json', *(f'{name}.json' for name in expected)}
            and {p.name for p in (frozen_dir / 'episodes').glob('*.json')} == {f'{name}.json' for name in expected},
            'Fixture and episode file sets differ from the registered cases')
    old_seeds, old_episodes, old_devices, old_windows, old_count = historical_signatures()
    new_windows = set()
    retrieval = budget['retrieval_protocol']
    for entry in entries:
        case_id = entry['case_id']
        class_id, variant = expected[case_id]
        seed, _, device_id = case_identity(class_id, variant)
        require(seed not in old_seeds and case_id not in old_episodes and device_id not in old_devices,
                f'{case_id}: historical ID or seed overlap')
        file = f'{case_id}.json'
        require(entry['file'] == file, f'{case_id}: unexpected file name')
        episode_data = (frozen_dir / 'episodes' / file).read_bytes()
        fixture_data = (frozen_dir / file).read_bytes()
        require(sha256(episode_data) == entry['source_episode_sha256']
                and sha256(fixture_data) == entry['fixture_sha256'], f'{case_id}: file hash mismatch')
        episode = read_json(frozen_dir / 'episodes' / file)
        fixture = read_json(frozen_dir / file)
        label = CLASS_MAPPING[class_id]
        require(episode['episode_id'] == fixture['case_id'] == case_id
                and episode['class_id'] == entry['class_id'] == fixture['class_id'] == class_id
                and episode['fault_class'] == entry['fault_class'] == fixture['fault_class'] == label
                and episode['generator_seed'] == seed and episode['device_id'] == device_id
                and fixture['source_episode_hash'] == entry['source_episode_sha256']
                and fixture['source_dataset_version'] == VERSION and fixture['fixture_status'] == 'fixture_frozen',
                f'{case_id}: independent case metadata mismatch')
        onset = ONSETS.get(class_id)
        start = onset - 10 if onset is not None else 45
        end = start + WINDOW_SIZE
        rows = episode['steps']
        recovery = 100 if class_id in RECOVERIES else None
        require(len(rows) == LENGTH and [row['step'] for row in rows] == list(range(LENGTH))
                and episode['pilot_window_start'] == fixture['pilot_window_start'] == start
                and episode['pilot_window_end_exclusive'] == fixture['pilot_window_end_exclusive'] == end
                and episode['fault_onset_step'] == fixture['fault_onset_step'] == onset
                and episode['preexisting_fault'] == (class_id in PREEXISTING)
                and episode['recovery_start_step'] == fixture['recovery_start_step'] == recovery
                and episode['recovery_duration_steps'] == RECOVERIES.get(class_id)
                and not (episode['recovery_in_primary_pilot'] or fixture['recovery_in_primary_pilot']),
                f'{case_id}: episode design mismatch')
        numeric_steps(rows)
        expected_window = [{key: row[key] for key in ['timestamp', *FEATURE_COLUMNS]} for row in rows[start:end]]
        require(fixture['sensor_window'] == expected_window and all(
            row['timestamp'] == (OBSERVATION_START + timedelta(minutes=5 * index)).isoformat()
            for index, row in enumerate(expected_window)), f'{case_id}: fixture does not match episode window')
        window_hash = sensor_hash(numeric_steps(expected_window))
        require(window_hash not in old_windows and window_hash not in new_windows
                and window_hash == entry['sensor_window_sha256'], f'{case_id}: duplicate numeric sensor window')
        new_windows.add(window_hash)
        require(fixture['generation_budget_sha256'] == budget_hash and fixture['generation_budget'] == budget
                and fixture['edge_model_sha256'] == model_hash and fixture['edge_scaler_sha256'] == scaler_hash,
                f'{case_id}: fixture budget or model hash mismatch')
        snapshot = EvidenceSnapshot.from_dict(fixture['evidence_snapshot'])
        payloads = {item['evidence_id']: item['payload'] for item in fixture['evidence_snapshot']['items']}
        edge = fixture['edge_prediction']
        domain = fixture['system_type']
        require(set(edge) == EDGE_EVIDENCE_KEYS and edge['system_id'] == device_id
                and edge['system_type'] == domain == episode['system_type']
                and edge['model_backend'] == 'onnxruntime'
                and snapshot.created_at == SNAPSHOT_TIME
                and snapshot.snapshot_hash == entry['snapshot_sha256']
                and payloads['sensor_window:0001']['steps'] == expected_window
                and payloads['edge_prediction:0001'] == edge
                and list(snapshot.allowed_evidence_ids) == fixture['evidence_ids'],
                f'{case_id}: invalid or label-bearing evidence snapshot')
        passages = fixture['retrieval_results']
        require(fixture['retrieval_query'] == retrieval_query(edge, domain)
                and len(passages) <= retrieval['retrieved_passage_cap']
                and all(AgentTools.document_domain(doc) == doc['retrieval_domain']
                        and doc['retrieval_domain'] in {domain, 'GENERAL'} and doc['requested_domain'] == domain
                        and doc['retrieval_score_threshold'] == retrieval['minimum_raw_tfidf_cosine_score']
                        and doc['retrieval_score'] >= retrieval['minimum_raw_tfidf_cosine_score'] for doc in passages),
                f'{case_id}: retrieval boundary mismatch')
        require([item['payload'] for item in fixture['evidence_snapshot']['items'] if item['kind'] == 'retrieved_passage']
                == passages and fixture['alert_history'] == [], f'{case_id}: fixture and snapshot evidence differ')
    require(manifest['historical_episodes_checked'] == old_count and len(new_windows) == 36,
            'Independence audit differs from freeze metadata')
    return manifest


def freeze():
    budget, budget_hash = require_budget()
    require_design(budget)
    if FIXTURES.exists():
        raise FileExistsError(f'{FIXTURES} already exists. Use --verify to check the existing freeze.')
    model_hash, scaler_hash = sha256(MODEL.read_bytes()), sha256(SCALER.read_bytes())
    _, _, _, _, old_count = historical_signatures()
    engine, tools = EdgeInferenceEngine(MODEL), AgentTools()
    stage = Path(tempfile.mkdtemp(prefix='fixture_freeze_staging_', dir=FIXTURES.parent))
    (stage / 'episodes').mkdir()
    entries = []
    try:
        for class_id in sorted(CLASS_MAPPING):
            for variant in range(VARIANTS_PER_CLASS):
                episode = make_episode(class_id, variant)
                episode_data = canonical(episode)
                episode_hash = sha256(episode_data)
                fixture = create_fixture(episode, episode_hash, engine, tools, budget, budget_hash,
                                         model_hash, scaler_hash)
                fixture_data = canonical(fixture)
                case_id = episode['episode_id']
                name = f'{case_id}.json'
                (stage / 'episodes' / name).write_bytes(episode_data)
                (stage / name).write_bytes(fixture_data)
                entries.append({
                    'case_id': case_id, 'class_id': class_id, 'fault_class': episode['fault_class'], 'file': name,
                    'source_episode_sha256': episode_hash, 'fixture_sha256': sha256(fixture_data),
                    'snapshot_sha256': fixture['evidence_snapshot']['snapshot_hash'],
                    'sensor_window_sha256': sensor_hash(numeric_steps(fixture['sensor_window'])),
                })
        manifest = {
            'schema_version': '1.0', 'fixture_status': 'fixture_frozen', 'source_dataset_version': VERSION,
            'source_design': 'Memo Table 2 and approved Phase 2 episode recipes',
            'generation_budget_sha256': budget_hash, 'edge_model_sha256': model_hash, 'edge_scaler_sha256': scaler_hash,
            'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'generator_seed_base': SEED_BASE,
            'historical_episodes_checked': old_count, 'fixtures': entries,
        }
        manifest['manifest_hash'] = sha256(canonical(manifest))
        (stage / 'manifest.json').write_bytes(canonical(manifest))
        verified = verify(stage)
        stage.rename(FIXTURES)
    except Exception as error:
        raise RuntimeError(f'No freeze was published. Inspect the staging directory {stage}.') from error
    return verified


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='Verify the existing frozen files without rewriting them')
    args = parser.parse_args()
    result = verify() if args.verify else freeze()
    counts = Counter(item['class_id'] for item in result['fixtures'])
    print(f"Verified {sum(counts.values())} fixtures across {len(counts)} classes. Manifest SHA-256 {result['manifest_hash']}")
