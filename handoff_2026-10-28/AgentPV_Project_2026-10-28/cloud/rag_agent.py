"""ReAct-style LLM agent with RAG and configurable LLM integration."""
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import httpx
from dotenv import load_dotenv
from pydantic import ValidationError

from cloud.claim_audit import audit_claims
from cloud.experiment_logging import ExperimentLogger
from cloud.tools import get_tools
from common.contracts import RecommendationPayload
from common.evidence import EvidenceSnapshot


load_dotenv()

OLLAMA_HEALTH_TIMEOUT_SECONDS = 2.0
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _project_path(value: str | Path) -> Path:
    """Resolve a configured path and require it to remain inside the project."""
    path = Path(value)
    resolved = (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("Experiment artifact paths must remain inside the project root") from exc
    return resolved


def _portable_path(value: str | Path) -> str:
    """Represent a project artifact using a portable POSIX-style relative path."""
    return _project_path(value).relative_to(PROJECT_ROOT).as_posix()


def build_retrieval_query(alert: Dict, system_type: str) -> str:
    """Build a semantic query without noisy machine-specific numeric readings."""
    fault_class = str(alert.get("fault_class", "Unknown"))
    expanded_fault = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", fault_class.replace("_", " "))
    feature_names = " ".join(
        str(name).replace("_", " ")
        for name in alert.get("sensor_snapshot", {}).keys()
    )
    return " ".join([
        fault_class,
        expanded_fault,
        system_type,
        str(alert.get("severity", "monitor")),
        feature_names,
    ])


class ReActAgent:
    """Cloud agent that uses DeepSeek/Ollama when available and falls back safely."""

    def __init__(
        self,
        use_local_llm: bool = True,
        model_name: Optional[str] = None,
        enable_rag: bool = True,
        include_reasoning_trace: bool = True,
        tools=None,
        experiment_log_path: Optional[str] = None,
    ):
        self.tools = tools or get_tools()
        self.experiment_logger = ExperimentLogger(experiment_log_path)
        self.enable_rag = enable_rag
        self.include_reasoning_trace = include_reasoning_trace
        self.llm_disabled = not use_local_llm
        self.provider = os.getenv("LLM_PROVIDER", "deepseek").strip().lower()
        self.model_name = model_name or self._default_model_name()
        self.ollama_url = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        self.deepseek_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "")
        self.request_timeout = float(os.getenv("LLM_TIMEOUT", os.getenv("OLLAMA_TIMEOUT", "4")))
        self.evidence_log_dir = _project_path(
            os.getenv("EVIDENCE_LOG_DIR", "reports/phase1/evidence_snapshots")
        )
        self.llm_status = self._check_llm() if use_local_llm else {
            "available": False,
            "reason": "disabled",
            "provider": self.provider,
            "model": self.model_name,
            "host": self._provider_host(),
        }
        self.use_local_llm = self.llm_status["available"]

    def _default_model_name(self) -> str:
        if self.provider == "deepseek":
            return os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
        return os.getenv("OLLAMA_MODEL", "llama3.2:3b")

    def _provider_host(self) -> str:
        return self.deepseek_url if self.provider == "deepseek" else self.ollama_url

    def _check_llm(self) -> Dict:
        if self.provider == "deepseek":
            return self._check_deepseek()
        if self.provider == "ollama":
            return self._check_ollama()
        return {
            "available": False,
            "reason": f"unsupported provider: {self.provider}",
            "provider": self.provider,
            "model": self.model_name,
            "host": self._provider_host(),
        }

    def _check_deepseek(self) -> Dict:
        if not self.deepseek_api_key:
            return {
                "available": False,
                "reason": "DEEPSEEK_API_KEY is not configured",
                "provider": "deepseek",
                "model": self.model_name,
                "host": self.deepseek_url,
            }
        try:
            response = httpx.post(
                f"{self.deepseek_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.deepseek_api_key}"},
                json={
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": "Return only valid JSON."},
                        {"role": "user", "content": "Return {\"status\":\"ready\"}."},
                    ],
                    "temperature": 0,
                    "max_tokens": 20,
                    "thinking": {"type": "disabled"},
                    "response_format": {"type": "json_object"},
                },
                timeout=8,
            )
            response.raise_for_status()
            return {
                "available": True,
                "reason": "ready",
                "provider": "deepseek",
                "model": self.model_name,
                "host": self.deepseek_url,
            }
        except Exception as exc:
            return {
                "available": False,
                "reason": f"deepseek unavailable: {exc}",
                "provider": "deepseek",
                "model": self.model_name,
                "host": self.deepseek_url,
            }

    def _check_ollama(self) -> Dict:
        try:
            response = httpx.get(
                f"{self.ollama_url}/api/tags",
                timeout=OLLAMA_HEALTH_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            models = response.json().get("models", [])
            names = {m.get("name") for m in models}
            if self.model_name in names:
                return {
                    "available": True,
                    "reason": "ready",
                    "provider": "ollama",
                    "model": self.model_name,
                    "host": self.ollama_url,
                }
            return {
                "available": False,
                "reason": f"model '{self.model_name}' is not pulled",
                "provider": "ollama",
                "model": self.model_name,
                "host": self.ollama_url,
                "installed_models": sorted(n for n in names if n),
            }
        except Exception as exc:
            return {
                "available": False,
                "reason": f"ollama unavailable: {exc}",
                "provider": "ollama",
                "model": self.model_name,
                "host": self.ollama_url,
            }

    def _call_llm(self, prompt: str, timeout: Optional[float] = None) -> Dict:
        if self.provider == "deepseek":
            return self._call_deepseek(prompt, timeout=timeout)
        return self._call_ollama(prompt, timeout=timeout)

    def _call_deepseek(self, prompt: str, timeout: Optional[float] = None) -> Dict:
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))
        output_cap = int(os.getenv("LLM_OUTPUT_TOKEN_CAP", "2048"))
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are AgentPV, a safety-focused maintenance assistant for PV solar "
                        "and battery energy storage systems. Return only valid JSON."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": output_cap,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
        }
        response = httpx.post(
            f"{self.deepseek_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.deepseek_api_key}"},
            json=payload,
            timeout=timeout or self.request_timeout,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return self._parse_json_response(content)

    def _call_ollama(self, prompt: str, timeout: Optional[float] = None) -> Dict:
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))
        output_cap = int(os.getenv("LLM_OUTPUT_TOKEN_CAP", "2048"))
        context_length = int(os.getenv("LLM_CONTEXT_LENGTH", "16384"))
        payload = {
            "model": self.model_name,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are AgentPV, a safety-focused maintenance assistant for PV solar "
                        "and battery energy storage systems. Return only valid JSON."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": temperature, "num_predict": output_cap, "num_ctx": context_length},
        }
        response = httpx.post(
            f"{self.ollama_url}/api/chat",
            json=payload,
            timeout=timeout or self.request_timeout,
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
        return self._parse_json_response(content)

    def _parse_json_response(self, content: str) -> Dict:
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if not match:
                raise
            return json.loads(match.group(0))

    def _execute_tool_bundle(self, alert: Dict) -> Dict:
        fault_class = alert.get("fault_class", "Unknown")
        system_id = alert.get("system_id", "unknown")
        severity = alert.get("severity", "monitor")
        confidence = float(alert.get("confidence", 0.0))

        system_type = str(alert.get("system_type", "")).upper()
        if system_type not in {"PV", "BESS"}:
            system_type = "BESS" if str(fault_class).startswith("BESS_") else "PV"
        query = build_retrieval_query(alert, system_type)
        knowledge = (
            self.tools.retrieve_knowledge(query, top_k=3, domain=system_type)
            if self.enable_rag else []
        )
        history = self.tools.get_system_history(system_id, window_hours=24)
        rul = self.tools.estimate_rul(system_id, fault_class)
        escalation = None

        if severity == "critical" and confidence >= 0.75:
            escalation = self.tools.escalate(
                system_id,
                f"{fault_class} classified as critical with confidence {confidence:.2f}",
            )

        edge_prediction = {
            key: value
            for key, value in alert.items()
            if key not in {"sensor_window"}
        }
        evidence_snapshot = EvidenceSnapshot.from_parts(
            event_id=alert.get("event_id") or f"event-{system_id}-{alert.get('timestamp', '')}",
            sensor_window=alert.get("sensor_window", []),
            edge_prediction=edge_prediction,
            alert_history=history,
            retrieved_passages=knowledge,
        )

        return {
            "knowledge": knowledge,
            "history": history,
            "rul": rul,
            "escalation": escalation,
            "evidence_snapshot": evidence_snapshot,
            "retrieval_policy": {
                "domain": system_type,
                "cross_domain_action": "excluded",
                "minimum_score": getattr(self.tools, "retrieval_score_threshold", None),
            },
        }

    def _build_prompt(self, alert: Dict, tool_results: Dict) -> str:
        snapshot = tool_results["evidence_snapshot"]
        return f"""
Use only the following immutable evidence snapshot:
{json.dumps(snapshot.to_dict(), ensure_ascii=False, separators=(',', ':'))}

Allowed evidence IDs:
{json.dumps(snapshot.allowed_evidence_ids, ensure_ascii=False, separators=(',', ':'))}

Reason using this ReAct flow:
1. Observe the edge prediction and full sensor window.
2. Use only evidence IDs present in the allowed list.
3. If evidence is missing or insufficient, state that limitation instead of inventing a cause.
4. Report a specific, bounded operator recommendation.
5. The quoted_values field is ONLY for exact numeric values in sensor_window:0001.
   For edge_prediction, alert_history, or knowledge evidence, use quoted_values: [].
   Never put edge_prediction:0001 or a knowledge ID in quoted_values.
   step_index is the 0-to-49 position inside this snapshot, not the source episode step.

Return exactly this JSON schema:
{{
  "recommended_action": "specific operator instruction",
  "urgency": "immediate | scheduled | monitor",
  "reasoning_trace": ["step 1", "step 2", "step 3"],
  "knowledge_sources": ["allowed evidence ID"],
  "atomic_claims": [
    {{
      "claim_id": "claim-01",
      "claim_type": "observation | diagnosis | causal | recommendation | uncertainty",
      "text": "one independently checkable claim",
      "evidence_ids": ["allowed evidence ID"],
      "quoted_values": [{{
        "evidence_id": "sensor_window:0001", "feature": "temperature",
        "step_index": 49, "value": 58.2, "unit": "degC"
      }}]
    }}
  ],
  "confidence": "low | medium | high"
}}
""".strip()

    def _fallback_recommendation(self, alert: Dict, tool_results: Dict, reason: str) -> Dict:
        fault_class = alert.get("fault_class", "Unknown")
        severity = alert.get("severity", "monitor")
        confidence = float(alert.get("confidence", 0.5))

        if severity == "critical":
            recommended_action = "Immediately place the system in a safe state and dispatch maintenance for inspection."
            urgency = "immediate"
        elif severity == "warning":
            recommended_action = "Schedule inspection within 7 days and monitor the affected sensor trend daily."
            urgency = "scheduled"
        else:
            recommended_action = "Continue monitoring, log the alert, and review trend data during the next routine check."
            urgency = "monitor"

        sources = [
            doc.get("title", "Unknown source")
            for doc in tool_results.get("knowledge", [])[:3]
        ]
        retrieval_note = (
            "Retrieved related maintenance guidance and recent system history."
            if sources
            else "No RAG documents were retrieved; recommendation relies on alert severity and built-in safety rules."
        )

        return {
            "recommended_action": recommended_action,
            "urgency": urgency,
            "reasoning_trace": [
                f"Observed {fault_class} with severity {severity} and confidence {confidence:.1%}.",
                retrieval_note,
                f"Used deterministic fallback because the LLM was unavailable: {reason}",
            ],
            "knowledge_sources": sources,
            "confidence": "high" if confidence > 0.8 else ("medium" if confidence > 0.6 else "low"),
            "atomic_claims": [{
                "claim_id": "claim-01",
                "claim_type": "recommendation",
                "text": recommended_action,
                "evidence_ids": ["edge_prediction:0001"],
                "quoted_values": [],
            }],
            "llm_backend": "fallback",
            "llm_error": reason,
        }

    @staticmethod
    def _format_source_details(tool_results: Dict) -> List[Dict]:
        details = []
        seen = set()
        for doc in tool_results.get("knowledge", [])[:3]:
            key = doc.get("id") or doc.get("title")
            if key in seen:
                continue
            seen.add(key)
            metadata = doc.get("source_metadata", {})
            details.append({
                "evidence_id": f"knowledge:{doc.get('id') or len(details) + 1}",
                "document_title": doc.get("title", "Unknown document"),
                "fault_type": doc.get("fault_type", "General"),
                "source_name": doc.get("source", "Unknown source"),
                "source_url": doc.get("source_url", ""),
                "authors": metadata.get("authors", "Not specified"),
                "study_or_project": metadata.get("study_or_project", "Not specified"),
                "experiment_or_scope": metadata.get("experiment_or_scope", "Not specified"),
                "relevance_to_agentpv": metadata.get("relevance_to_agentpv", "Not specified"),
                "retrieval_score": doc.get("retrieval_score"),
                "retrieval_domain": doc.get("retrieval_domain"),
                "retrieval_score_threshold": doc.get("retrieval_score_threshold"),
            })
        return details

    def process_alert(
        self,
        alert: Dict,
        max_iterations: int = 3,
        llm_timeout_override: Optional[float] = None,
    ) -> Dict:
        self.tools.record_alert(alert)
        tool_results = self._execute_tool_bundle(alert)
        evidence_snapshot = tool_results["evidence_snapshot"]
        safe_event_id = re.sub(r"[^A-Za-z0-9_.-]", "_", evidence_snapshot.event_id)
        evidence_path = evidence_snapshot.write_json(
            self.evidence_log_dir / f"{safe_event_id}.json"
        )

        if not self.use_local_llm and not self.llm_disabled:
            self.llm_status = self._check_llm()
            self.use_local_llm = self.llm_status["available"]

        initial_raw = None
        repaired_raw = None
        initial_violations = []
        repair_attempted = False
        repair_succeeded = False

        if not self.use_local_llm:
            result = self._fallback_recommendation(
                alert,
                tool_results,
                self.llm_status.get("reason", "LLM disabled"),
            )
            payload = RecommendationPayload.model_validate({
                key: result[key] for key in RecommendationPayload.model_fields
            })
            audit = audit_claims(payload, evidence_snapshot)
        else:
            try:
                prompt = self._build_prompt(alert, tool_results)
                initial_raw = self._call_llm(prompt, timeout=llm_timeout_override)
                try:
                    payload = RecommendationPayload.model_validate(initial_raw)
                    initial_audit = audit_claims(payload, evidence_snapshot)
                    initial_violations = initial_audit.to_dict()["violations"]
                except ValidationError as exc:
                    payload = None
                    initial_audit = None
                    initial_violations = [{"code": "schema_validation", "message": str(exc)}]

                if payload is None or not initial_audit.valid:
                    repair_attempted = True
                    repair_prompt = (
                        prompt + "\n\nThe first response failed deterministic validation. "
                        "Correct only the listed violations and return the full JSON object. "
                        "This is the only repair attempt.\nViolations:\n" +
                        json.dumps(initial_violations, indent=2) + "\nFirst response:\n" +
                        json.dumps(initial_raw, indent=2)
                    )
                    repaired_raw = self._call_llm(repair_prompt, timeout=llm_timeout_override)
                    payload = RecommendationPayload.model_validate(repaired_raw)
                    audit = audit_claims(payload, evidence_snapshot)
                    repair_succeeded = audit.valid
                else:
                    audit = initial_audit

                if not audit.valid:
                    raise ValueError("Controlled repair failed deterministic claim validation")
                result = payload.model_dump()
                result["llm_backend"] = f"{self.provider}:{self.model_name}"
            except Exception as exc:
                result = self._fallback_recommendation(alert, tool_results, str(exc))
                payload = RecommendationPayload.model_validate({
                    key: result[key] for key in RecommendationPayload.model_fields
                })
                audit = audit_claims(payload, evidence_snapshot)

        result.setdefault("recommended_action", "Continue monitoring and review the alert.")
        result.setdefault("urgency", "monitor")
        result.setdefault("reasoning_trace", [])
        if not self.include_reasoning_trace:
            result["reasoning_trace"] = []
        result.setdefault("knowledge_sources", [])
        result["source_details"] = self._format_source_details(tool_results)
        result.setdefault("confidence", "medium")
        result.setdefault("atomic_claims", [])
        result["schema_version"] = "3.0"
        result["claim_audit"] = {
            **audit.to_dict(),
            "repair_attempted": repair_attempted,
            "repair_succeeded": repair_succeeded,
        }
        result["fault_class"] = alert.get("fault_class", "Unknown")
        result["severity"] = alert.get("severity", "monitor")
        result["event_id"] = evidence_snapshot.event_id
        result["evidence_snapshot_hash"] = evidence_snapshot.snapshot_hash
        result["allowed_evidence_ids"] = list(evidence_snapshot.allowed_evidence_ids)
        portable_evidence_path = _portable_path(evidence_path)
        result["evidence_snapshot_path"] = portable_evidence_path
        result["retrieval_policy"] = tool_results["retrieval_policy"]
        result["tool_calls"] = {
            "retrieve_knowledge": len(tool_results["knowledge"]),
            "get_system_history": len(tool_results["history"]),
            "estimate_rul": True,
            "escalate": tool_results["escalation"] is not None,
        }
        result["generated_at"] = datetime.now().isoformat()
        self.experiment_logger.write({
            "event_id": evidence_snapshot.event_id,
            "snapshot_hash": evidence_snapshot.snapshot_hash,
            "snapshot_path": portable_evidence_path,
            "provider": self.provider,
            "model": self.model_name,
            "initial_raw": initial_raw,
            "initial_violations": initial_violations,
            "repair_attempted": repair_attempted,
            "repaired_raw": repaired_raw,
            "repair_succeeded": repair_succeeded,
            "final_audit": audit.to_dict(),
            "final_backend": result["llm_backend"],
        })
        return result
