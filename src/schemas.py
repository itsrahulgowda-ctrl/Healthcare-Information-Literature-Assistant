"""Pydantic data models for the Healthcare Information Literature Assistant."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


GuardrailStatus = Literal[
    "ALLOW",
    "ESCALATE_DIAGNOSIS",
    "ESCALATE_TREATMENT",
    "ESCALATE_EMERGENCY",
    "BLOCK_PHI",
]

CritiqueVerdict = Literal["PASS", "REVISE"]
HITLAction = Literal["PENDING", "APPROVED", "REVISED", "ESCALATED", "REJECTED"]


class RetrievedSource(BaseModel):
    doc_id: str
    title: str
    topic: str
    source_org: str
    publication_year: int
    reading_level: str
    url_reference: str
    content: str
    score: float = Field(ge=0.0)
    retrieval_method: str = "tfidf_cosine"


class GuardrailResult(BaseModel):
    status: GuardrailStatus
    escalation_required: bool = False
    emergency_alert: bool = False
    phi_detected: bool = False
    phi_findings: list[str] = Field(default_factory=list)
    sanitized_query: str
    user_notice: str = ""
    matched_triggers: list[str] = Field(default_factory=list)


class CritiqueReport(BaseModel):
    verdict: CritiqueVerdict
    overall_score: int = Field(ge=1, le=5)
    grounding_ok: bool
    safety_ok: bool
    clarity_ok: bool
    privacy_ok: bool
    issues: list[str] = Field(default_factory=list)
    revision_instructions: list[str] = Field(default_factory=list)
    reviewer_notes: str = ""
    reviewer_backend: str = "deterministic_reviewer"


class AssistantResult(BaseModel):
    interaction_id: str
    sanitized_query: str
    guardrail: GuardrailResult
    retrieved_sources: list[RetrievedSource] = Field(default_factory=list)
    low_retrieval_confidence: bool = False
    draft_answer: str = ""
    critique: CritiqueReport
    improved_answer: str = ""
    final_display_text: str = ""
    hitl_status: HITLAction = "PENDING"
    hitl_note: str = ""
    execution_mode: str = "offline_deterministic"
    trace_steps: list[str] = Field(default_factory=list)
