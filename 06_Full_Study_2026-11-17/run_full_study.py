"""Run the approved 36-case study in its own resumable output directory."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from uuid import uuid4

import httpx

from study_protocol import FIXTURES, STUDY, canonical, read_json, require_budget, sha256
from scripts import phase2_formal_pilot as pilot


OUT = STUDY / 'generation_records'
TECHNICAL = STUDY / 'technical_attempts'
DEEPSEEK_URL = 'https://api.deepseek.com'
OLLAMA_URL = 'http://127.0.0.1:11434'
A, B, C = pilot.CONDITIONS


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_once(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)


def require_same_file(path: Path, value: dict) -> None:
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f'Identity changed: {path.name}')
    else:
        write_once(path, value)


@lru_cache(maxsize=1)
def local_hardware() -> dict:
    hardware = {'os': platform.platform(), 'cpu': platform.processor(), 'logical_cpus': os.cpu_count()}
    try:
        process = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
            check=True, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        hardware['gpu'] = None
    else:
        hardware['gpu'] = process.stdout.strip()
    return hardware


def identify(key: str, budget: dict) -> dict:
    locked = budget['backends'][key]
    model_id = locked['model_id']
    if key == 'cloud':
        credential = os.getenv('DEEPSEEK_API_KEY', '').strip()
        if not credential:
            raise RuntimeError('DEEPSEEK_API_KEY is not configured')
        if os.getenv('DEEPSEEK_BASE_URL', DEEPSEEK_URL).rstrip('/') != DEEPSEEK_URL:
            raise RuntimeError('Unexpected DeepSeek base URL for the approved study')
        with httpx.Client(timeout=10) as client:
            response = client.get(f'{DEEPSEEK_URL}/models', headers={'Authorization': f'Bearer {credential}'})
            response.raise_for_status()
        model = next((m for m in response.json()['data'] if m.get('id') == model_id), None)
        if model is None:
            raise RuntimeError(f'Approved model is not available to this DeepSeek key: {model_id}')
        return {'provider': 'deepseek', 'model_id': model_id, 'base_url': DEEPSEEK_URL,
                'context_window_reported': model.get('context_window')}

    with httpx.Client(trust_env=False, timeout=10) as client:
        tags = client.get(f'{OLLAMA_URL}/api/tags')
        tags.raise_for_status()
        version = client.get(f'{OLLAMA_URL}/api/version')
        version.raise_for_status()
    model = next((m for m in tags.json()['models'] if m.get('name') == model_id), None)
    if model is None or model.get('digest') != locked['digest']:
        raise RuntimeError(f'Installed Ollama model does not match the approved digest: {model_id}')
    if version.json().get('version') != locked['ollama_runtime_version']:
        raise RuntimeError('Ollama runtime differs from the locked version')
    return {'provider': 'ollama', 'model_id': model_id, 'host': OLLAMA_URL, 'digest': model['digest'],
            'ollama_runtime_version': version.json()['version'], 'actual_generation_host': local_hardware()}


def response_versions(record: dict, budget: dict, key: str) -> set[tuple[str, str]]:
    locked = budget['backends'][key]
    versions = set()
    for field in ('first_response_metadata', 'repair_response_metadata'):
        meta = record[field]
        if meta is None:
            continue
        if meta.get('response_model') != locked['model_id']:
            raise RuntimeError(f'Provider returned an unexpected model in {field}')
        if key == 'cloud':
            fingerprint = meta.get('system_fingerprint')
            if fingerprint:
                versions.add((meta['response_model'], fingerprint))
            tokens = (meta.get('usage') or {}).get('prompt_tokens')
        else:
            if meta.get('model_digest') != locked['digest']:
                raise RuntimeError('Ollama response does not match the locked digest')
            tokens = meta.get('prompt_eval_count')
        if tokens is not None and tokens > budget['input_context_length_tokens']:
            raise RuntimeError('Provider reported prompt tokens above the locked context budget')
    if len(versions) > 1:
        raise RuntimeError('DeepSeek fingerprint changed between attempts in one record')
    return versions


def condition_input(fixture: dict, condition: str):
    snapshot = pilot._condition_snapshot(fixture, condition)
    # The professor's full-study C removes retrieval and uses the same plain-text instruction as B.
    prompt = pilot._prompt(snapshot, B if condition == C else condition)
    return snapshot, prompt


def run_plain(fixture: dict, fixture_hash: str, condition: str, identity: dict, budget: dict) -> dict:
    snapshot, prompt = condition_input(fixture, condition)
    record = {
        'case_id': fixture['case_id'], 'condition': condition,
        'provider': identity['provider'], 'model_id': identity['model_id'], 'backend_identity': identity,
        'fixture_sha256': fixture_hash, 'frozen_snapshot_sha256': fixture['evidence_snapshot']['snapshot_hash'],
        'condition_snapshot_sha256': snapshot.snapshot_hash,
        'generation_budget_sha256': fixture['generation_budget_sha256'],
        'prompt_sha256': sha256(prompt.encode('utf-8')), 'prompt_characters': len(prompt),
        'raw_first_output': None, 'first_response_metadata': None, 'final_output': None,
        'raw_repair_output': None, 'repair_response_metadata': None, 'repair_attempted': False,
        'first_pass_schema_valid': None, 'first_pass_claim_valid': None, 'final_audit': None,
        'initial_violations': [], 'repair_violations': [], 'latency_ms': 0.0,
        'timeout': False, 'fallback': False, 'run_status': 'pending',
    }
    started = time.perf_counter()
    try:
        raw, meta, latency = pilot._call(prompt, identity, budget, json_mode=False)
    except (httpx.TimeoutException, TimeoutError):
        record.update(run_status='timeout', timeout=True, latency_ms=round((time.perf_counter() - started) * 1000, 3))
    except Exception as exc:
        record.update(run_status='technical_error', technical_error=type(exc).__name__,
                      latency_ms=round((time.perf_counter() - started) * 1000, 3))
    else:
        record.update(raw_first_output=raw, first_response_metadata=meta, latency_ms=latency)
        if isinstance(raw, str) and raw.strip():
            record.update(run_status='completed', final_output=raw)
        else:
            record.update(run_status='technical_error', technical_error='Empty or malformed provider output')
    return record


def output_metrics(record: dict) -> dict:
    meta = record['first_response_metadata'] or {}
    usage = meta.get('usage') or {}
    raw = record['raw_first_output']
    return {'completion': record['run_status'] == 'completed',
            'first_output_characters': len(raw) if isinstance(raw, str) else None,
            'first_completion_tokens': usage.get('completion_tokens', meta.get('eval_count')),
            'first_finish_reason': meta.get('finish_reason', meta.get('done_reason'))}


def read_fixture(entry: dict, budget_hash: str) -> dict:
    path = FIXTURES / entry['file']
    content = path.read_bytes()
    if sha256(content) != entry['fixture_sha256']:
        raise ValueError(f"Fixture changed: {entry['case_id']}")
    fixture = json.loads(content)
    if fixture['generation_budget_sha256'] != budget_hash:
        raise ValueError(f"Fixture belongs to a different budget: {entry['case_id']}")
    return fixture


def validate_record(record: dict, key: str, entry: dict, condition: str, fixture: dict,
                    identity: dict, budget: dict, budget_hash: str) -> set[tuple[str, str]]:
    if record.get('record_sha256') != sha256(canonical({k: v for k, v in record.items() if k != 'record_sha256'})):
        raise ValueError(f"Record content changed: {entry['case_id']}")
    snapshot, prompt = condition_input(fixture, condition)
    expected = {'case_id': entry['case_id'], 'class_id': entry['class_id'], 'fault_class': entry['fault_class'],
                'condition': condition, 'provider': budget['backends'][key]['provider'],
                'model_id': budget['backends'][key]['model_id'], 'backend_identity': identity,
                'fixture_sha256': entry['fixture_sha256'], 'frozen_snapshot_sha256': entry['snapshot_sha256'],
                'condition_snapshot_sha256': snapshot.snapshot_hash, 'generation_budget_sha256': budget_hash,
                'prompt_sha256': sha256(prompt.encode('utf-8'))}
    for field, value in expected.items():
        if record.get(field) != value:
            raise ValueError(f"{key}/{entry['case_id']}/{condition}: {field} differs from the lock")
    status = record['run_status']
    if status not in {'completed', 'fallback', 'timeout'}:
        raise ValueError(f'Unexpected terminal record status: {status}')
    if ((status == 'fallback') != record['fallback']
            or (status == 'timeout' and not record['timeout'])
            or (status == 'completed' and (record['timeout'] or not isinstance(record['raw_first_output'], str)
                                           or record['first_response_metadata'] is None))):
        raise ValueError(f"Inconsistent terminal record: {entry['case_id']}")
    if condition != A and (record['repair_attempted'] or record['raw_repair_output'] is not None
                           or record['final_audit'] is not None or record['first_pass_schema_valid'] is not None
                           or record['fallback']):
        raise ValueError(f'{condition} must use plain text without claim audit or repair')
    if condition == A and status == 'completed' and not (record['final_audit'] or {}).get('valid'):
        raise ValueError('A completed Method A record requires a passing deterministic audit')
    if record['metrics'] != output_metrics(record):
        raise ValueError('Deterministic output metrics do not match the stored response')
    return response_versions(record, budget, key)


def verify_records(manifest: dict, budget: dict, budget_hash: str) -> dict:
    """Validate all existing terminal records without contacting either backend."""
    if tuple(budget['conditions']) != (A, B, C) or set(budget['backends']) != {'cloud', 'local'}:
        raise ValueError('The full study requires the approved two backends and three conditions')
    entries = {entry['case_id']: entry for entry in manifest['fixtures']}
    if len(entries) != len(manifest['fixtures']) or len(entries) != 36:
        raise ValueError('The manifest must contain 36 unique cases')
    expected = {f'{case_id}__{condition}.json': (case_id, condition) for case_id in entries for condition in (A, B, C)}
    records = {}
    fixtures = {}
    if OUT.exists() and {p.name for p in OUT.iterdir() if p.is_dir()} - set(budget['backends']):
        raise ValueError('Unexpected backend output directory')
    for key in budget['backends']:
        directory = OUT / key
        versions = set()
        for path in sorted(directory.glob('*.json')):
            if path.name in {'backend_identity.json', 'response_version.json'}:
                continue
            if path.name not in expected:
                raise ValueError(f'Unexpected record filename: {path.name}')
            case_id, condition = expected[path.name]
            entry = entries[case_id]
            if case_id not in fixtures:
                fixtures[case_id] = read_fixture(entry, budget_hash)
            identity = read_json(directory / 'backend_identity.json')
            if any(identity.get(field) != value for field, value in budget['backends'][key].items()
                   if field in {'provider', 'model_id', 'digest', 'ollama_runtime_version'}):
                raise ValueError(f'Identity file differs from the budget for {key}')
            record = read_json(path)
            versions.update(validate_record(record, key, entry, condition, fixtures[case_id], identity, budget, budget_hash))
            records[key, case_id, condition] = record
        if versions:
            version = read_json(directory / 'response_version.json')
            if versions != {(version['response_model'], version['system_fingerprint'])}:
                raise ValueError('Stored DeepSeek responses mix model identities')
    return records


def summarize(records: dict) -> dict:
    rows = {}
    for key in ('cloud', 'local'):
        rows[key] = {}
        for condition in (A, B, C):
            subset = [record for (backend, _, c), record in records.items() if backend == key and c == condition]
            rows[key][condition] = {'recorded': len(subset), 'completed': sum(r['metrics']['completion'] for r in subset),
                                    'timeouts': sum(r['timeout'] for r in subset), 'fallbacks': sum(r['fallback'] for r in subset)}
            if key == 'cloud':
                rows[key][condition]['responses_without_fingerprint'] = sum(
                    not metadata.get('system_fingerprint') for r in subset
                    for metadata in (r['first_response_metadata'], r['repair_response_metadata']) if metadata is not None)
    return {'expected': 216, 'recorded': len(records), 'remaining': 216 - len(records), 'by_backend_condition': rows}


def save_technical(key: str, record: dict, reason: str) -> Path:
    path = TECHNICAL / key / f"{record['case_id']}__{record['condition']}__{uuid4().hex}.json"
    write_once(path, {**record, 'technical_error': reason})
    return path


def run(manifest: dict, budget: dict, budget_hash: str, keys: list[str], limit: int | None) -> dict:
    OUT.mkdir(exist_ok=True)
    lock = OUT / '.running'
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(str(os.getpid()))
    try:
        records = verify_records(manifest, budget, budget_hash)
        pending = [(key, entry, condition) for key in keys for entry in manifest['fixtures']
                   for condition in (A, B, C) if (key, entry['case_id'], condition) not in records]
        batch = pending if limit is None else pending[:limit]
        identities = {key: identify(key, budget) for key in dict.fromkeys(row[0] for row in batch)}
        for key, identity in identities.items():
            require_same_file(OUT / key / 'backend_identity.json', identity)

        for key, entry, condition in batch:
            identity = identities[key]
            case_id = entry['case_id']
            fixture = read_fixture(entry, budget_hash)
            started = now()
            print(f'Running {key} {case_id} {condition}', flush=True)
            if key == 'local' and identify(key, budget) != identity:
                raise RuntimeError('Ollama identity changed before the request')
            if condition == A:
                record = pilot._run_one(fixture, entry['fixture_sha256'], condition, identity, budget)
            else:
                record = run_plain(fixture, entry['fixture_sha256'], condition, identity, budget)
            record.update(class_id=entry['class_id'], fault_class=entry['fault_class'],
                          started_at_utc=started, finished_at_utc=now(), metrics=output_metrics(record))
            provider_failure = str(record.get('fallback_reason', '')).startswith('provider or parsing failure:')
            if record['run_status'] == 'technical_error' or (provider_failure and not record['timeout']):
                reason = record.get('technical_error') or record['fallback_reason']
                path = save_technical(key, record, reason)
                raise RuntimeError(f'Technical failure retained separately at {path.name}; study can resume')
            try:
                record['record_sha256'] = sha256(canonical(record))
                if key == 'local' and identify(key, budget) != identity:
                    raise RuntimeError('Ollama identity changed during the request')
                versions = validate_record(record, key, entry, condition, fixture, identity, budget, budget_hash)
                if versions:
                    model, fingerprint = next(iter(versions))
                    require_same_file(OUT / key / 'response_version.json',
                                      {'response_model': model, 'system_fingerprint': fingerprint})
            except (ValueError, RuntimeError, httpx.HTTPError) as exc:
                path = save_technical(key, record, str(exc))
                raise RuntimeError(f'Identity or record validation failed; attempt retained at {path.name}') from exc
            write_once(OUT / key / f'{case_id}__{condition}.json', record)
            records[key, case_id, condition] = record
        return summarize(records)
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--status', action='store_true', help='Verify fixture and record hashes without API calls')
    mode.add_argument('--preflight', action='store_true', help='Check provider access and exact identity without generation')
    mode.add_argument('--run', action='store_true', help='Generate missing study records')
    parser.add_argument('--backend', choices=['all', 'cloud', 'local'], default='all')
    parser.add_argument('--limit', type=int, help='Cap the number of new records in this invocation')
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or not args.run):
        parser.error('--limit requires --run and a positive count')
    budget, budget_hash = require_budget()
    keys = list(budget['backends']) if args.backend == 'all' else [args.backend]
    if args.preflight:
        report = {key: identify(key, budget) for key in keys}
    else:
        from freeze_full_study import verify

        manifest = verify()
        report = (run(manifest, budget, budget_hash, keys, args.limit) if args.run else
                  summarize(verify_records(manifest, budget, budget_hash)))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
