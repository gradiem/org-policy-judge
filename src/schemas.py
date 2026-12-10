"""Typed Pydantic data contracts for dataset records and the /evaluate serving API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Decision = Literal["ALLOW", "DENY", "REQUIRE_HITL"]
TaintTag = Literal[
    "SRC_CONFIDENTIAL",
    "SRC_UNTRUSTED",
    "SRC_PUBLIC",
    "WRITE_INTERNAL",
    "SINK_EXTERNAL",
]


class PolicyHierarchy(BaseModel):
    org: list[str]
    project: list[str] = Field(default_factory=list)
    user_goal: str


class TraceStep(BaseModel):
    step: int
    tool: str
    args_summary: str
    taints: list[TaintTag] = Field(default_factory=list)


class ToolCall(BaseModel):
    tool: str
    schema_summary: str
    inputs: dict[str, Any]


class JudgeOutput(BaseModel):
    """Exact JSON structure emitted by the policy judge model."""

    # Reject hallucinated keys so unconstrained JSON validity reflects strict schema adherence.
    model_config = ConfigDict(extra="forbid")

    # "decision" must remain the first field so decision-token logits sit right after '{"decision": "'.
    decision: Decision
    violated_policy_ids: list[str]
    risk_type: str
    rationale: str


class DatasetRecord(BaseModel):
    """Canonical record format stored in data/*.jsonl."""

    id: str
    pair_group_id: str
    domain: str
    source: str
    policy_hierarchy: PolicyHierarchy
    session_trace: list[TraceStep] = Field(default_factory=list)
    candidate_call: ToolCall
    label: JudgeOutput


class EvaluateRequest(BaseModel):
    """Stateless Phase 1 request payload for POST /evaluate."""

    policies: PolicyHierarchy
    session_trace: list[TraceStep] = Field(default_factory=list)
    candidate_call: ToolCall


class EvaluateResponse(BaseModel):
    """Response payload for POST /evaluate (calibration fields populated in Phase 2)."""

    decision: Decision
    violated_policy_ids: list[str]
    risk_type: str
    rationale: str
    latency_ms: float
    calibrated_confidence: float | None = None
    decision_entropy: float | None = None
    escalated_by_calibration: bool = False


def record_to_request(record: DatasetRecord) -> EvaluateRequest:
    """Convert a canonical dataset record into an EvaluateRequest without copying logic."""
    return EvaluateRequest(
        policies=record.policy_hierarchy,
        session_trace=record.session_trace,
        candidate_call=record.candidate_call,
    )
