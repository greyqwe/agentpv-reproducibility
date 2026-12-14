"""Freeze exactly 12 design-checked pilot fixtures, or verify an existing freeze."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cloud.rag_agent import build_retrieval_query  # noqa: E402
from cloud.tools import AgentTools  # noqa: E402
from common.evidence import EvidenceSnapshot  # noqa: E402
from edge.inference import EdgeInferenceEngine  # noqa: E402

DATA = ROOT / "data" / "phase2_design_v2"
FROZEN = ROOT / "data" / "phase2_frozen_2026-10-19_v3"
BUDGET = ROOT / "research" / "phase2_generation_budget_2026-10-19_v3.json"
MODEL = ROOT / "models" / "phase2_design_v2_model.onnx"
SCALER = MODEL.with_suffix(".scaler.json")
DESIGN_AUDIT = ROOT / "reports" / "phase2" / "design_v2_audit.json"
RETRIEVAL_AUDIT = ROOT / "reports" / "phase2" / "design_v2_retrieval_audit.json"


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def verify(frozen_dir: Path = FROZEN, budget_path: Path = BUDGET) -> dict:
    manifest = json.loads((frozen_dir / "manifest.json").read_text(encoding="utf-8"))
    errors = []
    if manifest.get("fixture_status") != "fixture_frozen" or len(manifest.get("fixtures", [])) != 12:
        errors.append("manifest status/count invalid")
    expected_manifest_hash = digest(canonical({k: v for k, v in manifest.items() if k != "manifest_hash"}))
    if manifest.get("manifest_hash") != expected_manifest_hash:
        errors.append("manifest hash mismatch")
    if manifest.get("generation_budget_sha256") != digest(budget_path.read_bytes()):
        errors.append("generation budget changed since freeze")
    if manifest.get("edge_model_sha256") != digest(MODEL.read_bytes()):
        errors.append("edge model changed since freeze")
    if manifest.get("edge_scaler_sha256") != digest(SCALER.read_bytes()):
        errors.append("edge scaler changed since freeze")
    for entry in manifest.get("fixtures", []):
        path = frozen_dir / entry["file"]
        content = path.read_bytes()
        if digest(content) != entry["fixture_sha256"]:
            errors.append(f"{entry['case_id']}: fixture file changed")
            continue
        fixture = json.loads(content)
        snapshot = fixture["evidence_snapshot"]
        snapshot_payload = {key: snapshot[key] for key in ("schema_version", "event_id", "items")}
        if digest(canonical(snapshot_payload)) != snapshot["snapshot_hash"]:
            errors.append(f"{entry['case_id']}: evidence snapshot hash mismatch")
        allowed = [item["evidence_id"] for item in snapshot["items"] if item["status"] == "available"]
        if allowed != snapshot["allowed_evidence_ids"] or allowed != fixture["evidence_ids"]:
            errors.append(f"{entry['case_id']}: evidence admission mismatch")
        domain = fixture["system_type"]
        for passage in fixture["retrieval_results"]:
            if passage["retrieval_domain"] not in {domain, "GENERAL"}:
                errors.append(f"{entry['case_id']}: cross-domain passage")
            if passage["retrieval_score"] < 0.10:
                errors.append(f"{entry['case_id']}: below-threshold passage")
        if fixture["fixture_status"] != "fixture_frozen" or len(fixture["sensor_window"]) != 50:
            errors.append(f"{entry['case_id']}: status or window invalid")
        if fixture["generation_budget"] != json.loads(budget_path.read_text(encoding="utf-8")):
            errors.append(f"{entry['case_id']}: budget changed")
    actual_files = {p.name for p in frozen_dir.glob("*.json") if p.name != "manifest.json"}
    expected_files = {entry["file"] for entry in manifest.get("fixtures", [])}
    if actual_files != expected_files:
        errors.append("fixture file set differs from manifest")
    return {"passed": not errors, "fixture_count": len(manifest.get("fixtures", [])),
            "manifest_hash": manifest.get("manifest_hash"), "errors": errors}


def freeze() -> dict:
    if FROZEN.exists():
        raise FileExistsError(f"Frozen directory already exists; use --verify: {FROZEN}")
    design = json.loads(DESIGN_AUDIT.read_text(encoding="utf-8"))
    retrieval = json.loads(RETRIEVAL_AUDIT.read_text(encoding="utf-8"))
    if not design["passed"] or not retrieval["passed"]:
        raise ValueError("Design and retrieval audits must pass before freeze")
    source = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    tests = sorted((item for item in source["episodes"] if item["split"] == "test"),
                   key=lambda item: item["class_id"])
    if len(tests) != 12 or {item["class_id"] for item in tests} != set(range(12)):
        raise ValueError("Exactly one test episode per class is required")
    budget_bytes = BUDGET.read_bytes()
    budget = json.loads(budget_bytes)
    if budget["retrieval_protocol"]["minimum_raw_tfidf_cosine_score"] != 0.10:
        raise ValueError("Frozen retrieval threshold must be 0.10")
    engine = EdgeInferenceEngine(MODEL)
    tools = AgentTools()
    FROZEN.mkdir(parents=True)
    entries = []
    for item in tests:
        episode = json.loads((DATA / "test" / f"{item['episode_id']}.json").read_text(encoding="utf-8"))
        candidate = {key: value for key, value in episode.items() if key != "episode_hash"}
        if digest(canonical(candidate)) != item["episode_hash"]:
            raise ValueError(f"Source episode hash mismatch: {item['episode_id']}")
        start, end = episode["pilot_window_start"], episode["pilot_window_end_exclusive"]
        onset = episode["fault_onset_step"]
        expected_start = onset - 10 if onset is not None else 45
        if start != expected_start or end != start + 50:
            raise ValueError(f"Window does not match memo design: {item['episode_id']}")
        window = [
            {**step, "system_id": episode["device_id"], "system_type": episode["system_type"]}
            for step in episode["steps"][start:end]
        ]
        alert = engine.predict_window(window)
        alert.update(episode_id=episode["episode_id"], episode_hash=episode["episode_hash"],
                     expected_fault_class=episode["fault_class"])
        domain = episode["system_type"]
        query = build_retrieval_query(alert, domain)
        passages = tools.retrieve_knowledge(query, top_k=3, domain=domain)
        if not passages:
            raise ValueError(f"No eligible retrieval for {item['episode_id']}")
        edge_prediction = {key: value for key, value in alert.items() if key != "sensor_window"}
        snapshot = EvidenceSnapshot.from_parts(
            event_id=alert["event_id"], sensor_window=alert["sensor_window"],
            edge_prediction=edge_prediction, alert_history=[], retrieved_passages=passages,
        )
        fixture = {
            "schema_version": "1.0", "fixture_status": "fixture_frozen",
            "case_id": episode["episode_id"], "class_id": episode["class_id"],
            "fault_class": episode["fault_class"], "system_type": domain,
            "source_dataset_version": source["dataset_version"],
            "source_manifest_hash": source["manifest_hash"],
            "source_episode_hash": episode["episode_hash"],
            "pilot_window_start": start, "pilot_window_end_exclusive": end,
            "fault_onset_step": onset, "pilot_window_basis": episode["pilot_window_basis"],
            "recovery_start_step": episode["recovery_start_step"],
            "recovery_in_primary_pilot": False,
            "sensor_window": alert["sensor_window"], "edge_prediction": edge_prediction,
            "alert_history": [], "retrieval_query": query, "retrieval_results": passages,
            "evidence_ids": list(snapshot.allowed_evidence_ids),
            "evidence_snapshot": snapshot.to_dict(),
            "generation_budget": budget,
            "generation_budget_sha256": digest(budget_bytes),
            "edge_model_sha256": digest(MODEL.read_bytes()),
            "edge_scaler_sha256": digest(SCALER.read_bytes()),
        }
        name = f"{episode['episode_id']}.json"
        payload = canonical(fixture)
        (FROZEN / name).write_bytes(payload)
        entries.append({"case_id": episode["episode_id"], "class_id": episode["class_id"],
                        "fault_class": episode["fault_class"], "file": name,
                        "fixture_sha256": digest(payload),
                        "snapshot_sha256": snapshot.snapshot_hash,
                        "source_episode_sha256": episode["episode_hash"]})
    manifest = {
        "schema_version": "1.0", "fixture_status": "fixture_frozen",
        "authorized_by": "AgentPV_P1_Fixes_Response.md, P1 fixes accepted and fixture freeze authorized",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset_version": source["dataset_version"],
        "source_manifest_hash": source["manifest_hash"],
        "generation_budget_sha256": digest(budget_bytes),
        "edge_model_sha256": digest(MODEL.read_bytes()),
        "edge_scaler_sha256": digest(SCALER.read_bytes()),
        "fixtures": entries,
    }
    manifest["manifest_hash"] = digest(canonical(manifest))
    (FROZEN / "manifest.json").write_bytes(canonical(manifest))
    result = verify()
    if not result["passed"]:
        raise RuntimeError(result["errors"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Verify existing frozen files without changing them")
    args = parser.parse_args()
    result = verify() if args.verify else freeze()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
