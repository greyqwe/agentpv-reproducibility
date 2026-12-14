"""Strict, versioned contracts for auditable AgentPV recommendations."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class QuotedSensorValue(BaseModel):
    """A numeric quote tied to one step in the frozen sensor window."""

    model_config = ConfigDict(extra="forbid", strict=True)

    evidence_id: str = Field(pattern=r"^sensor_window:[0-9]{4}$")
    feature: str = Field(min_length=1, max_length=80)
    step_index: int = Field(ge=0, le=49)
    value: float
    unit: str = Field(min_length=1, max_length=32)


class AtomicClaim(BaseModel):
    """Smallest independently auditable statement in a recommendation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    claim_id: str = Field(pattern=r"^claim-[0-9]{2}$")
    claim_type: Literal["observation", "diagnosis", "causal", "recommendation", "uncertainty"]
    text: str = Field(min_length=1, max_length=1000)
    evidence_ids: list[str] = Field(min_length=1, max_length=8)
    quoted_values: list[QuotedSensorValue] = Field(default_factory=list, max_length=8)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Claim text must not be blank")
        return value

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_are_unique(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("Evidence IDs must be non-empty")
        if len(values) != len(set(values)):
            raise ValueError("Evidence IDs must be unique within a claim")
        return values


class RecommendationPayload(BaseModel):
    """Fields authored by the model before server-side verification."""

    model_config = ConfigDict(extra="forbid", strict=True)

    recommended_action: str = Field(min_length=1, max_length=2000)
    urgency: Literal["immediate", "scheduled", "monitor"]
    reasoning_trace: list[str] = Field(default_factory=list, max_length=8)
    knowledge_sources: list[str] = Field(default_factory=list, max_length=5)
    confidence: Literal["low", "medium", "high"]
    atomic_claims: list[AtomicClaim] = Field(min_length=1, max_length=12)


class RecommendationResponse(RecommendationPayload):
    """Validated response plus server-controlled provenance and audit metadata."""

    model_config = ConfigDict(extra="allow", strict=True)

    schema_version: Literal["3.0"] = "3.0"
    claim_audit: dict

