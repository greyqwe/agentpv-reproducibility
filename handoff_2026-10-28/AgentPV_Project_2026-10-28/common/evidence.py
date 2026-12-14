"""Immutable, hashable evidence snapshots for controlled AgentPV experiments."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from common.constants import FEATURE_COLUMNS, WINDOW_SIZE


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class EvidenceItem:
    """One immutable evidence item stored as canonical JSON."""

    evidence_id: str
    kind: str
    status: str
    payload_json: str

    @classmethod
    def create(
        cls,
        evidence_id: str,
        kind: str,
        payload: Mapping[str, Any] | Sequence[Any],
        status: str = "available",
    ) -> "EvidenceItem":
        return cls(
            evidence_id=evidence_id,
            kind=kind,
            status=status,
            payload_json=_canonical_json(payload),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind,
            "status": self.status,
            "payload": json.loads(self.payload_json),
        }


@dataclass(frozen=True)
class EvidenceSnapshot:
    """Frozen evidence boundary supplied to one diagnostic generation attempt."""

    schema_version: str
    event_id: str
    created_at: str
    items: tuple[EvidenceItem, ...]
    snapshot_hash: str

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EvidenceSnapshot":
        """Load a frozen snapshot while checking its hash and admission list."""
        items = tuple(
            EvidenceItem.create(
                str(item["evidence_id"]), str(item["kind"]), item["payload"],
                status=str(item["status"]),
            )
            for item in value["items"]
        )
        hash_payload = {
            "schema_version": value["schema_version"],
            "event_id": value["event_id"],
            "items": [item.to_dict() for item in items],
        }
        actual_hash = hashlib.sha256(_canonical_json(hash_payload).encode("utf-8")).hexdigest()
        if actual_hash != value["snapshot_hash"]:
            raise ValueError("Frozen evidence snapshot hash mismatch")
        snapshot = cls(
            schema_version=str(value["schema_version"]),
            event_id=str(value["event_id"]),
            created_at=str(value["created_at"]),
            items=items,
            snapshot_hash=actual_hash,
        )
        if list(snapshot.allowed_evidence_ids) != value["allowed_evidence_ids"]:
            raise ValueError("Frozen evidence admission list mismatch")
        return snapshot

    @classmethod
    def from_parts(
        cls,
        *,
        event_id: str,
        sensor_window: Sequence[Mapping[str, Any]],
        edge_prediction: Mapping[str, Any],
        alert_history: Sequence[Mapping[str, Any]],
        retrieved_passages: Sequence[Mapping[str, Any]],
        created_at: str | None = None,
    ) -> "EvidenceSnapshot":
        window_status = "available" if len(sensor_window) == WINDOW_SIZE else "incomplete"
        items: list[EvidenceItem] = [
            EvidenceItem.create(
                "sensor_window:0001",
                "sensor_window",
                {
                    "window_size": len(sensor_window),
                    "expected_window_size": WINDOW_SIZE,
                    "feature_order": FEATURE_COLUMNS,
                    "steps": [dict(step) for step in sensor_window],
                },
                status=window_status,
            ),
            EvidenceItem.create(
                "edge_prediction:0001",
                "edge_prediction",
                dict(edge_prediction),
            ),
        ]

        if alert_history:
            for index, alert in enumerate(alert_history, start=1):
                items.append(
                    EvidenceItem.create(
                        f"history:{index:04d}",
                        "alert_history",
                        dict(alert),
                    )
                )
        else:
            items.append(
                EvidenceItem.create(
                    "history:missing",
                    "alert_history",
                    {"reason": "no history supplied"},
                    status="missing",
                )
            )

        if retrieved_passages:
            used_ids: set[str] = set()
            for index, passage in enumerate(retrieved_passages, start=1):
                source_id = str(passage.get("id") or f"{index:04d}")
                evidence_id = f"knowledge:{source_id}"
                while evidence_id in used_ids:
                    evidence_id = f"knowledge:{source_id}:{index:04d}"
                used_ids.add(evidence_id)
                score = float(passage.get("retrieval_score", 0.0))
                status = "distractor" if passage.get("is_distractor") else (
                    "zero_score" if score <= 0 else "available"
                )
                items.append(
                    EvidenceItem.create(
                        evidence_id,
                        "retrieved_passage",
                        dict(passage),
                        status=status,
                    )
                )
        else:
            items.append(
                EvidenceItem.create(
                    "retrieval:missing",
                    "retrieval_state",
                    {"reason": "no passage met the retrieval threshold"},
                    status="missing",
                )
            )

        hash_payload = {
            "schema_version": "1.0",
            "event_id": event_id,
            "items": [item.to_dict() for item in items],
        }
        snapshot_hash = hashlib.sha256(
            _canonical_json(hash_payload).encode("utf-8")
        ).hexdigest()
        return cls(
            schema_version="1.0",
            event_id=event_id,
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
            items=tuple(items),
            snapshot_hash=snapshot_hash,
        )

    @property
    def allowed_evidence_ids(self) -> tuple[str, ...]:
        return tuple(
            item.evidence_id
            for item in self.items
            if item.status == "available"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "created_at": self.created_at,
            "snapshot_hash": self.snapshot_hash,
            "allowed_evidence_ids": list(self.allowed_evidence_ids),
            "items": [item.to_dict() for item in self.items],
        }

    def write_json(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output

