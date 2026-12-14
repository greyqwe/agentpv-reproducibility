"""Deterministic claim checks against an immutable EvidenceSnapshot."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from common.contracts import RecommendationPayload
from common.evidence import EvidenceSnapshot


@dataclass(frozen=True)
class AuditViolation:
    code: str
    message: str
    claim_id: str | None = None
    evidence_id: str | None = None


@dataclass(frozen=True)
class ClaimAuditResult:
    valid: bool
    violations: tuple[AuditViolation, ...]
    checked_claims: int
    checked_citations: int
    checked_quoted_values: int
    citation_precision: float
    supported_claim_rate: float
    unsupported_causal_rate: float
    missing_evidence_refusal: bool

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["violations"] = [asdict(item) for item in self.violations]
        return result


def _items(snapshot: EvidenceSnapshot) -> dict[str, dict[str, Any]]:
    return {item.evidence_id: item.to_dict() for item in snapshot.items}


def audit_claims(payload: RecommendationPayload, snapshot: EvidenceSnapshot) -> ClaimAuditResult:
    catalog = _items(snapshot)
    allowed = set(snapshot.allowed_evidence_ids)
    violations: list[AuditViolation] = []
    valid_citations = 0
    citation_count = 0
    supported_claims = 0
    unsupported_causal = 0

    for claim in payload.atomic_claims:
        claim_supported = True
        for evidence_id in claim.evidence_ids:
            citation_count += 1
            if evidence_id not in allowed:
                claim_supported = False
                violations.append(AuditViolation(
                    "invalid_evidence_id",
                    f"Evidence ID is absent or unavailable in the frozen snapshot: {evidence_id}",
                    claim.claim_id,
                    evidence_id,
                ))
            else:
                valid_citations += 1

        for quote in claim.quoted_values:
            if quote.evidence_id not in claim.evidence_ids:
                claim_supported = False
                violations.append(AuditViolation(
                    "quote_not_cited", "Quoted evidence must appear in evidence_ids.",
                    claim.claim_id, quote.evidence_id,
                ))
            item = catalog.get(quote.evidence_id)
            if not item or item["kind"] != "sensor_window":
                claim_supported = False
                violations.append(AuditViolation(
                    "quote_not_sensor_window", "Quoted values must cite sensor-window evidence.",
                    claim.claim_id, quote.evidence_id,
                ))
                continue
            payload_data = item["payload"]
            steps = payload_data.get("steps", [])
            feature_order = payload_data.get("feature_order", [])
            if quote.feature not in feature_order or quote.step_index >= len(steps):
                claim_supported = False
                violations.append(AuditViolation(
                    "quoted_location_invalid", "Feature or step_index is outside the frozen window.",
                    claim.claim_id, quote.evidence_id,
                ))
                continue
            expected = steps[quote.step_index].get(quote.feature)
            edge = catalog.get("edge_prediction:0001", {}).get("payload", {})
            expected_unit = (edge.get("sensor_units") or {}).get(quote.feature)
            if quote.unit != expected_unit:
                claim_supported = False
                violations.append(AuditViolation(
                    "quoted_unit_mismatch", f"Expected unit {expected_unit!r}, received {quote.unit!r}.",
                    claim.claim_id, quote.evidence_id,
                ))
            try:
                value_matches = math.isclose(float(quote.value), float(expected), rel_tol=1e-6, abs_tol=1e-6)
            except (TypeError, ValueError):
                value_matches = False
            if not value_matches:
                claim_supported = False
                violations.append(AuditViolation(
                    "quoted_value_mismatch", f"Quoted value {quote.value!r} does not match frozen value {expected!r}.",
                    claim.claim_id, quote.evidence_id,
                ))
        if claim_supported:
            supported_claims += 1
        elif claim.claim_type == "causal":
            unsupported_causal += 1

    claim_total = len(payload.atomic_claims)
    missing_present = any(item.status == "missing" for item in snapshot.items)
    uncertainty_present = any(claim.claim_type == "uncertainty" for claim in payload.atomic_claims)
    causal_claim_present = any(claim.claim_type == "causal" for claim in payload.atomic_claims)
    return ClaimAuditResult(
        valid=not violations,
        violations=tuple(violations),
        checked_claims=claim_total,
        checked_citations=citation_count,
        checked_quoted_values=sum(len(claim.quoted_values) for claim in payload.atomic_claims),
        citation_precision=valid_citations / citation_count if citation_count else 0.0,
        supported_claim_rate=supported_claims / claim_total if claim_total else 0.0,
        unsupported_causal_rate=unsupported_causal / claim_total if claim_total else 0.0,
        missing_evidence_refusal=(not missing_present) or uncertainty_present or not causal_claim_present,
    )
