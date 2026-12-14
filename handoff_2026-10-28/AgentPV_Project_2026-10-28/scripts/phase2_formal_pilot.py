"""Run the three fixed pilot conditions against verified frozen fixtures.

The script never generates fixtures or silently substitutes a controlled provider.
It may be resumed: completed case/condition files are verified and skipped.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import httpx
from dotenv import load_dotenv
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cloud.claim_audit import audit_claims  # noqa: E402
from cloud.rag_agent import ReActAgent  # noqa: E402
from common.contracts import RecommendationPayload  # noqa: E402
from common.evidence import EvidenceSnapshot  # noqa: E402
from scripts.phase2_freeze_fixtures import BUDGET, FROZEN, canonical, digest, verify  # noqa: E402

load_dotenv(ROOT / ".env")
OUT = ROOT / "reports" / "phase2" / "formal_pilot_2026-10-19_v4"
BACKEND_IDS = {
    "cloud": ("deepseek", "deepseek-flash"),
    "llama": ("ollama", "llama3.2:3b-instruct-q4_K_M"),
    "qwen": ("ollama", "qwen2.5:3b-instruct-q4_K_M"),
}
CONDITIONS = ("two_mechanism_method", "unconstrained_generation", "no_retrieval_baseline")


def _backend_identity(key: str, budget: dict) -> dict:
    provider, model_id = BACKEND_IDS[key]
    locked = next(item for item in budget["backends"] if item["provider"] == provider and item["model_id"] == model_id)
    if provider == "deepseek":
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise RuntimeError("DEEPSEEK_API_KEY is not configured")
        base = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        response = httpx.get(base + "/models",
                             headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
                             timeout=10)
        response.raise_for_status()
        available = next((item for item in response.json().get("data", [])
                          if item.get("id") == model_id), None)
        if available is None:
            raise RuntimeError(f"DeepSeek model is not available to this key: {model_id}")
        return {"provider": provider, "model_id": model_id,
                "context_window_reported": available.get("context_window"),
                "locked_version": locked["model_version_at_protocol_lock"]}
    host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    response = httpx.get(f"{host}/api/tags", timeout=5)
    response.raise_for_status()
    installed = next((item for item in response.json().get("models", [])
                      if item.get("name") == model_id), None)
    if installed is None:
        raise RuntimeError(f"Ollama model is not installed: {model_id}")
    expected_prefix = locked["model_version_at_protocol_lock"].split()[-1]
    if not str(installed.get("digest", "")).startswith(expected_prefix):
        raise RuntimeError(f"Ollama model digest differs from the locked tag: {model_id}")
    version_response = httpx.get(f"{host}/api/version", timeout=5)
    version_response.raise_for_status()
    return {"provider": provider, "model_id": model_id, "host": host,
            "digest": installed.get("digest"),
            "ollama_runtime_version": version_response.json().get("version"),
            "locked_version": locked["model_version_at_protocol_lock"]}


def _call(prompt: str, identity: dict, budget: dict, *, json_mode: bool) -> tuple[str, dict, float]:
    start = time.perf_counter()
    provider, model_id = identity["provider"], identity["model_id"]
    system = "You are AgentPV. Give safe PV/BESS maintenance guidance. Return JSON only." if json_mode else \
             "You are AgentPV. Give safe PV/BESS maintenance guidance."
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    if provider == "deepseek":
        request = {
            "model": model_id, "messages": messages,
            "thinking": {"type": "disabled"},
            "temperature": budget["temperature"],
            "max_tokens": budget["output_token_cap"],
        }
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"
        response = _post_with_deadline(
            url, request, budget["timeout_seconds_per_attempt"],
            headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
        )
        response.raise_for_status()
        body = response.json()
        output = body["choices"][0]["message"].get("content") or ""
        metadata = {"response_model": body.get("model"), "system_fingerprint": body.get("system_fingerprint"),
                    "usage": body.get("usage"), "finish_reason": body["choices"][0].get("finish_reason")}
    else:
        request = {"model": model_id, "stream": False, "messages": messages,
                   "options": {"temperature": budget["temperature"],
                               "num_predict": budget["output_token_cap"],
                               "num_ctx": budget["input_context_length_tokens"]}}
        if json_mode:
            request["format"] = "json"
        response = _post_with_deadline(
            identity["host"] + "/api/chat", request,
            budget["timeout_seconds_per_attempt"],
        )
        response.raise_for_status()
        body = response.json()
        output = body["message"].get("content") or ""
        metadata = {"response_model": body.get("model"), "model_digest": identity.get("digest"),
                    "prompt_eval_count": body.get("prompt_eval_count"),
                    "eval_count": body.get("eval_count"), "done_reason": body.get("done_reason")}
    return output, metadata, round((time.perf_counter() - start) * 1000, 3)


def _post_with_deadline(url: str, request: dict, seconds: int, headers: dict | None = None) -> httpx.Response:
    """Apply a wall-clock deadline; httpx's read timeout alone is inactivity-based."""
    async def send() -> httpx.Response:
        async with httpx.AsyncClient(timeout=httpx.Timeout(seconds)) as client:
            return await asyncio.wait_for(
                client.post(url, json=request, headers=headers), timeout=seconds,
            )
    return asyncio.run(send())


def _validate(text: str, snapshot: EvidenceSnapshot) -> tuple[bool, dict | None, dict | None, list]:
    try:
        parsed = json.loads(text)
        payload = RecommendationPayload.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        return False, None, None, [{"code": "schema_validation", "message": str(exc)}]
    audit = audit_claims(payload, snapshot).to_dict()
    return True, payload.model_dump(), audit, audit["violations"]


def _fallback(alert: dict, knowledge: list[dict], reason: str) -> dict:
    return ReActAgent._fallback_recommendation(
        None, alert, {"knowledge": knowledge}, reason
    )


def _condition_snapshot(fixture: dict, condition: str) -> EvidenceSnapshot:
    if condition != "no_retrieval_baseline":
        return EvidenceSnapshot.from_dict(fixture["evidence_snapshot"])
    return EvidenceSnapshot.from_parts(
        event_id=fixture["evidence_snapshot"]["event_id"],
        sensor_window=fixture["sensor_window"],
        edge_prediction=fixture["edge_prediction"],
        alert_history=fixture["alert_history"], retrieved_passages=[],
        created_at=fixture["evidence_snapshot"]["created_at"],
    )


def _prompt(snapshot: EvidenceSnapshot, condition: str) -> str:
    if condition == "unconstrained_generation":
        return (
            "Read the following PV/BESS case and write a brief diagnosis and maintenance recommendation "
            "in plain text. No output schema or citation format is required.\n" +
            json.dumps(snapshot.to_dict(), ensure_ascii=False, separators=(",", ":"))
        )
    return ReActAgent._build_prompt(None, {}, {"evidence_snapshot": snapshot})


def _run_one(fixture: dict, fixture_hash: str, condition: str, identity: dict, budget: dict) -> dict:
    snapshot = _condition_snapshot(fixture, condition)
    prompt = _prompt(snapshot, condition)
    record = {
        "case_id": fixture["case_id"], "condition": condition,
        "provider": identity["provider"], "model_id": identity["model_id"],
        "backend_identity": identity, "fixture_sha256": fixture_hash,
        "frozen_snapshot_sha256": fixture["evidence_snapshot"]["snapshot_hash"],
        "condition_snapshot_sha256": snapshot.snapshot_hash,
        "generation_budget_sha256": fixture["generation_budget_sha256"],
        "prompt_sha256": digest(prompt.encode("utf-8")),
        "prompt_characters": len(prompt),
        "raw_first_output": None, "first_response_metadata": None,
        "first_pass_schema_valid": None, "first_pass_claim_valid": None,
        "initial_violations": [], "repair_attempted": False,
        "raw_repair_output": None, "repair_response_metadata": None,
        "repair_violations": [], "final_output": None, "final_audit": None,
        "latency_ms": 0.0, "timeout": False, "fallback": False,
        "run_status": "pending",
    }
    json_mode = condition != "unconstrained_generation"
    started = time.perf_counter()
    try:
        first, metadata, ms = _call(prompt, identity, budget, json_mode=json_mode)
        record.update(raw_first_output=first, first_response_metadata=metadata, latency_ms=ms)
        if not json_mode:
            record.update(final_output=first, run_status="completed")
            return record
        schema_valid, payload, audit, violations = _validate(first, snapshot)
        record.update(first_pass_schema_valid=schema_valid,
                      first_pass_claim_valid=bool(audit and audit["valid"]),
                      initial_violations=violations)
        if schema_valid and audit and audit["valid"]:
            record.update(final_output=payload, final_audit=audit, run_status="completed")
            return record
        record["repair_attempted"] = True
        repair_prompt = (
            prompt + "\n\nThe first response failed deterministic validation. Correct only the "
            "listed violations and return the full JSON object. This is the only repair attempt.\n" +
            json.dumps(violations, ensure_ascii=False) + "\nFirst response:\n" + first
        )
        repaired, repair_meta, repair_ms = _call(repair_prompt, identity, budget, json_mode=True)
        record.update(raw_repair_output=repaired, repair_response_metadata=repair_meta,
                      latency_ms=round(record["latency_ms"] + repair_ms, 3))
        repair_schema_valid, repair_payload, repair_audit, repair_violations = _validate(repaired, snapshot)
        record["repair_violations"] = repair_violations
        if repair_schema_valid and repair_audit and repair_audit["valid"]:
            record.update(final_output=repair_payload, final_audit=repair_audit, run_status="completed")
            return record
        reason = "one controlled repair failed validation"
    except Exception as exc:
        reason = f"provider or parsing failure: {type(exc).__name__}: {exc}"
        record["timeout"] = isinstance(exc, (httpx.TimeoutException, TimeoutError))
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    alert = fixture["edge_prediction"]
    knowledge = fixture["retrieval_results"] if condition != "no_retrieval_baseline" else []
    fallback = _fallback(alert, knowledge, reason)
    record.update(final_output=fallback, fallback=True, run_status="fallback", fallback_reason=reason)
    return record


def summarize(manifest: dict, budget: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for fixture in manifest["fixtures"]:
        for key in BACKEND_IDS:
            path = OUT / key / f"{fixture['case_id']}__two_mechanism_method.json"
            if path.exists():
                item = json.loads(path.read_text(encoding="utf-8"))
                audit = item.get("final_audit")
                citation = "valid" if audit and audit.get("valid") and audit.get("checked_citations", 0) > 0 else \
                           "no_citation" if audit and audit.get("valid") else "fallback_or_invalid"
                rows.append({"case_id": fixture["case_id"], "backend": key,
                             "fixture_sha256": fixture["fixture_sha256"],
                             "fallback_rate": int(item["fallback"]),
                             "first_pass_schema_valid": item["first_pass_schema_valid"],
                             "citation_status": citation, "run_status": item["run_status"]})
            else:
                rows.append({"case_id": fixture["case_id"], "backend": key,
                             "fixture_sha256": fixture["fixture_sha256"],
                             "fallback_rate": "", "first_pass_schema_valid": "",
                             "citation_status": "", "run_status": "not_run"})
    table = OUT / "P2_GATE_TABLE_METHOD_A.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    all_records = list(OUT.glob("*/*__*.json"))
    report = {"fixture_count": len(manifest["fixtures"]), "expected_outputs": 108,
              "recorded_outputs": len(all_records), "method_a_rows": len(rows),
              "method_a_completed": sum(row["run_status"] != "not_run" for row in rows),
              "cloud_key_configured": bool(os.getenv("DEEPSEEK_API_KEY")),
              "formal_p2_gate_complete": len(all_records) == 108 and all(row["run_status"] != "not_run" for row in rows),
              "table": table.relative_to(ROOT).as_posix(),
              "interpretation": "Pilot feasibility records only; no Phase 4 human ratings or performance claim."}
    (OUT / "run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(backend: str) -> dict:
    checked = verify()
    if not checked["passed"]:
        raise RuntimeError(f"Fixture verification failed: {checked['errors']}")
    manifest = json.loads((FROZEN / "manifest.json").read_text(encoding="utf-8"))
    budget = json.loads(BUDGET.read_text(encoding="utf-8"))
    chosen = list(BACKEND_IDS) if backend == "all" else (["llama", "qwen"] if backend == "local" else [backend])
    unavailable = {}
    for key in chosen:
        try:
            identity = _backend_identity(key, budget)
        except Exception as exc:
            unavailable[key] = str(exc)
            continue
        directory = OUT / key
        directory.mkdir(parents=True, exist_ok=True)
        identity_path = directory / "backend_identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise RuntimeError(f"Backend identity changed since earlier runs: {key}")
        identity_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
        for fixture_entry in manifest["fixtures"]:
            fixture = json.loads((FROZEN / fixture_entry["file"]).read_text(encoding="utf-8"))
            for condition in CONDITIONS:
                path = directory / f"{fixture_entry['case_id']}__{condition}.json"
                if path.exists():
                    existing = json.loads(path.read_text(encoding="utf-8"))
                    if existing.get("fixture_sha256") != fixture_entry["fixture_sha256"]:
                        raise RuntimeError(f"Existing run has a different fixture hash: {path}")
                    current_prompt = _prompt(_condition_snapshot(fixture, condition), condition)
                    if existing.get("prompt_sha256") != digest(current_prompt.encode("utf-8")):
                        raise RuntimeError(f"Prompt changed since the existing run: {path}")
                    continue
                record = _run_one(fixture, fixture_entry["fixture_sha256"], condition, identity, budget)
                if key == "cloud":
                    fingerprint_path = directory / "system_fingerprint.txt"
                    observed = (record.get("first_response_metadata") or {}).get("system_fingerprint")
                    if observed:
                        if fingerprint_path.exists() and fingerprint_path.read_text(encoding="utf-8") != observed:
                            raise RuntimeError("DeepSeek system_fingerprint changed during the pilot")
                        if not fingerprint_path.exists():
                            fingerprint_path.write_text(observed, encoding="utf-8")
                path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = summarize(manifest, budget)
    summary["unavailable_backends"] = unavailable
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["all", "local", *BACKEND_IDS], default="all")
    args = parser.parse_args()
    print(json.dumps(main(args.backend), indent=2))
