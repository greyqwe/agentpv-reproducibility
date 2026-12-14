"""Agent tools for RAG retrieval and decision support."""
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class AgentTools:
    """Callable tools available to the cloud agent."""

    def __init__(self, knowledge_base_path=None):
        if knowledge_base_path is None:
            knowledge_base_path = Path(__file__).parent / "knowledge_base" / "documents.json"

        with open(knowledge_base_path, "r", encoding="utf-8") as f:
            self.kb = json.load(f)

        metadata_path = knowledge_base_path.parent / "source_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                self.source_metadata = json.load(f)
        else:
            self.source_metadata = {}

        self.documents = self.kb["documents"]
        self.retrieval_score_threshold = float(
            os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.10")
        )
        if not 0.0 <= self.retrieval_score_threshold <= 1.0:
            raise ValueError("RETRIEVAL_SCORE_THRESHOLD must be between 0 and 1")
        self.alert_history_db = {}
        self.escalation_events = []
        self._enrich_documents()
        self._build_retrieval_index()

    def _enrich_documents(self):
        for doc in self.documents:
            metadata = self.source_metadata.get(doc.get("source", ""), {})
            if metadata:
                doc["source_metadata"] = metadata

    def _build_retrieval_index(self):
        self.doc_texts = [
            " ".join([
                doc.get("title", ""),
                doc.get("fault_type", ""),
                doc.get("severity", ""),
                doc.get("content", ""),
                doc.get("source", ""),
                doc.get("source_metadata", {}).get("authors", ""),
                doc.get("source_metadata", {}).get("study_or_project", ""),
            ])
            for doc in self.documents
        ]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.doc_matrix = self.vectorizer.fit_transform(self.doc_texts)

    @staticmethod
    def document_domain(doc: Dict) -> str:
        """Return the operational domain encoded by a knowledge-base passage."""
        source_id = str(doc.get("id", "")).lower()
        fault_type = str(doc.get("fault_type", "")).upper()
        if fault_type.startswith("PV_") or source_id.startswith(("pv_", "diagnostic_pv_")):
            return "PV"
        if fault_type.startswith("BESS_") or source_id.startswith(("bess_", "diagnostic_bess_")):
            return "BESS"
        return "GENERAL"

    def retrieve_knowledge(
        self,
        query: str,
        top_k: int = 3,
        *,
        domain: str | None = None,
        min_score: float | None = None,
    ) -> List[Dict]:
        """Retrieve passages after enforcing domain and score boundaries."""
        if not query:
            return []

        requested_domain = str(domain or "").strip().upper() or None
        if requested_domain not in {None, "PV", "BESS"}:
            raise ValueError("domain must be PV, BESS, or omitted")
        threshold = self.retrieval_score_threshold if min_score is None else float(min_score)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.doc_matrix)[0]
        ranked = scores.argsort()[::-1]

        results = []
        for idx in ranked:
            score = float(scores[idx])
            if score <= 0 or score < threshold:
                break
            doc = dict(self.documents[int(idx)])
            passage_domain = self.document_domain(doc)
            if requested_domain and passage_domain not in {requested_domain, "GENERAL"}:
                continue
            doc["retrieval_score"] = round(score, 4)
            doc["retrieval_domain"] = passage_domain
            doc["requested_domain"] = requested_domain
            doc["retrieval_score_threshold"] = threshold
            results.append(doc)
            if len(results) >= top_k:
                break

        return results

    def get_system_history(self, system_id: str, window_hours: int = 24) -> List[Dict]:
        """Return recent alert history for a system."""
        alerts = self.alert_history_db.get(system_id, [])
        cutoff_time = datetime.now(timezone.utc) - timedelta(hours=window_hours)

        recent = []
        for alert in alerts:
            try:
                timestamp = datetime.fromisoformat(alert.get("timestamp", "2000-01-01T00:00:00"))
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=timezone.utc)
            except ValueError:
                timestamp = datetime.min.replace(tzinfo=timezone.utc)
            if timestamp > cutoff_time:
                recent.append(alert)

        return recent[-10:]

    def estimate_rul(self, system_id: str, fault_type: str = None) -> Dict:
        """Estimate remaining useful life using a simple fault-history heuristic."""
        history = self.get_system_history(system_id, window_hours=720)
        fault_counts = {}
        for alert in history:
            ftype = alert.get("fault_class", "Unknown")
            fault_counts[ftype] = fault_counts.get(ftype, 0) + 1

        system_type = "PV"
        if any(str(key).startswith("BESS_") for key in fault_counts) or (
            fault_type and fault_type.startswith("BESS_")
        ):
            system_type = "BESS"

        base_rul_years = {"PV": 15, "BESS": 8}[system_type]
        total_faults = sum(fault_counts.values())
        degradation_factor = 1.0

        if total_faults > 10:
            degradation_factor = 0.7
        elif total_faults > 5:
            degradation_factor = 0.85

        if any("ThermalAnomaly" in key for key in fault_counts):
            degradation_factor *= 0.5
        if any("BypassDiodeFault" in key for key in fault_counts):
            degradation_factor *= 0.8

        estimated_rul_years = base_rul_years * degradation_factor
        return {
            "system_id": system_id,
            "system_type": system_type,
            "estimated_rul_years": round(estimated_rul_years, 1),
            "estimated_rul_days": round(estimated_rul_years * 365),
            "confidence": "medium" if total_faults > 0 else "low",
            "degradation_factor": round(degradation_factor, 3),
            "recent_faults": fault_counts,
        }

    def escalate(self, system_id: str, reason: str) -> Dict:
        """Log an escalation event for human intervention."""
        escalation_log = {
            "timestamp": datetime.now().isoformat(),
            "system_id": system_id,
            "reason": reason,
            "status": "escalated",
            "assigned_to": "duty_engineer@example.com",
        }
        self.escalation_events.append(escalation_log)
        print(f"[ESCALATION] {json.dumps(escalation_log, indent=2)}")
        return escalation_log

    def record_alert(self, alert: Dict):
        """Store alert in recent in-memory history."""
        system_id = alert.get("system_id", "unknown")
        self.alert_history_db.setdefault(system_id, []).append(alert)
        if len(self.alert_history_db[system_id]) > 1000:
            self.alert_history_db[system_id] = self.alert_history_db[system_id][-1000:]


_tools_instance = None


def get_tools():
    global _tools_instance
    if _tools_instance is None:
        _tools_instance = AgentTools()
    return _tools_instance
