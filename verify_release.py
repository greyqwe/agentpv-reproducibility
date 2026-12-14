"""Replay the mechanical checks on the portable AgentPV research archive."""

import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parent / "06_Full_Study_2026-11-17"))

from freeze_full_study import (  # noqa: E402
    MODEL, SCALER, case_identity, make_episode, numeric_steps, require, require_design, sensor_hash,
)
from run_full_study import A, condition_input, read_fixture, summarize, verify_records  # noqa: E402
from scripts.phase2_formal_pilot import _validate  # noqa: E402
from study_protocol import (  # noqa: E402
    BUDGET_PATH, FIXTURES, LOCK_PATH, PROJECT, STUDY, canonical, read_json, sha256,
    verify_prompt_templates,
)
from common.constants import FEATURE_COLUMNS  # noqa: E402


def verify_release_budget():
    raw = BUDGET_PATH.read_bytes()
    budget_hash = sha256(raw)
    require(LOCK_PATH.read_text(encoding="utf-8").split() == [budget_hash, BUDGET_PATH.name],
            "Generation budget lock mismatch")
    budget = json.loads(raw)
    prompt_path = STUDY / budget["prompt_lock_file"]
    require(sha256(prompt_path.read_bytes()) == budget["prompt_sha256"], "Prompt lock mismatch")
    prompt_lock = read_json(prompt_path)
    archived_runner = PROJECT / "scripts" / "phase2_formal_pilot.py"
    require(sha256(archived_runner.read_bytes()) == prompt_lock["historical_runner_sha256"],
            "Prompt lock does not match the archived runner")
    verify_prompt_templates(prompt_lock)
    return budget, budget_hash


def verify_release_fixtures(budget, budget_hash):
    require_design(budget)
    manifest = read_json(FIXTURES / "manifest.json")
    manifest_payload = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    require(sha256(canonical(manifest_payload)) == manifest["manifest_hash"], "Manifest hash mismatch")
    require(manifest["generation_budget_sha256"] == budget_hash, "Manifest budget mismatch")
    require(sha256(MODEL.read_bytes()) == manifest["edge_model_sha256"]
            and sha256(SCALER.read_bytes()) == manifest["edge_scaler_sha256"], "Model or scaler hash mismatch")
    entries = manifest["fixtures"]
    case_files = {f'{entry["case_id"]}.json' for entry in entries}
    require(len(case_files) == len(entries) == budget["fixture_design"]["scenario_count"], "Wrong case count")
    require({path.name for path in FIXTURES.glob("*.json")} == case_files | {"manifest.json"}
            and {path.name for path in (FIXTURES / "episodes").glob("*.json")} == case_files,
            "Unexpected fixture or episode files")

    fixtures = {}
    window_hashes = set()
    for entry in entries:
        case_id = entry["case_id"]
        require(entry["file"] == f"{case_id}.json", f"{case_id}: fixture filename mismatch")
        fixture = read_fixture(entry, budget_hash)
        episode_raw = (FIXTURES / "episodes" / entry["file"]).read_bytes()
        episode = json.loads(episode_raw)
        regenerated = make_episode(episode["class_id"], episode["variant"])
        require(sha256(episode_raw) == entry["source_episode_sha256"] and canonical(regenerated) == episode_raw,
                f"{case_id}: episode hash or regenerated episode differs")
        _, expected_case_id, _ = case_identity(episode["class_id"], episode["variant"])
        require(case_id == expected_case_id == fixture["case_id"]
                and entry["class_id"] == fixture["class_id"] == episode["class_id"]
                and entry["fault_class"] == fixture["fault_class"] == episode["fault_class"]
                and fixture["source_episode_hash"] == entry["source_episode_sha256"]
                and fixture["generation_budget"] == budget, f"{case_id}: case metadata mismatch")
        start, end = episode["pilot_window_start"], episode["pilot_window_end_exclusive"]
        expected_window = [{name: row[name] for name in ("timestamp", *FEATURE_COLUMNS)}
                           for row in episode["steps"][start:end]]
        window_hash = sensor_hash(numeric_steps(expected_window))
        require((start, end) == (fixture["pilot_window_start"], fixture["pilot_window_end_exclusive"])
                and len(expected_window) == budget["fixture_design"]["window_length"]
                and expected_window == fixture["sensor_window"]
                and window_hash == entry["sensor_window_sha256"] and window_hash not in window_hashes,
                f"{case_id}: invalid or repeated input window")
        snapshot, _ = condition_input(fixture, A)
        payloads = {item["evidence_id"]: item["payload"] for item in fixture["evidence_snapshot"]["items"]}
        require(snapshot.snapshot_hash == entry["snapshot_sha256"]
                and list(snapshot.allowed_evidence_ids) == fixture["evidence_ids"]
                and payloads["sensor_window:0001"]["steps"] == expected_window
                and payloads["edge_prediction:0001"] == fixture["edge_prediction"],
                f"{case_id}: evidence snapshot differs from the fixture")
        window_hashes.add(window_hash)
        fixtures[case_id] = fixture
    return manifest, fixtures


def violation_codes(violations):
    return [violation["code"] for violation in violations]


def replay_claim_audits(records, fixtures):
    first_count = 0
    repair_count = 0
    for (backend, case_id, condition), record in records.items():
        if condition != A:
            continue
        label = f"{backend}/{case_id}"
        snapshot, _ = condition_input(fixtures[case_id], A)
        schema_valid, payload, audit, violations = _validate(record["raw_first_output"], snapshot)
        passed_first = bool(audit and audit["valid"])
        require(schema_valid == record["first_pass_schema_valid"]
                and passed_first == record["first_pass_claim_valid"]
                and violation_codes(violations) == violation_codes(record["initial_violations"]),
                f"{label}: first-response verification differs")
        first_count += 1
        require(record["repair_attempted"] == (not passed_first), f"{label}: repair flag differs")
        if record["repair_attempted"]:
            require(isinstance(record["raw_repair_output"], str), f"{label}: archived repair is absent")
            _, payload, audit, violations = _validate(record["raw_repair_output"], snapshot)
            require(violation_codes(violations) == violation_codes(record["repair_violations"]),
                    f"{label}: repair verification differs")
            repair_count += 1
        passed_final = bool(audit and audit["valid"])
        require(passed_final == (record["run_status"] == "completed"), f"{label}: final audit status differs")
        if passed_final:
            require(payload == record["final_output"] and audit == record["final_audit"],
                    f"{label}: accepted payload or audit differs")
    return {"first_responses": first_count, "repairs": repair_count}


def main():
    budget, budget_hash = verify_release_budget()
    manifest, fixtures = verify_release_fixtures(budget, budget_hash)
    records = verify_records(manifest, budget, budget_hash)
    require(len(records) == budget["expected_generation_records"], "Incomplete backend/condition/case grid")
    result = summarize(records)
    result["frozen_fixtures"] = len(fixtures)
    result["replayed_claim_audits"] = replay_claim_audits(records, fixtures)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
