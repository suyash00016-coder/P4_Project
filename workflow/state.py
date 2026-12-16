"""Typed LangGraph workflow state for Project 4 Phases 3, 4, and 5."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from schemas.workflow_schemas import (
    ApprovalHistoryEntry,
    CaseAnalysisResult,
    ClassificationResult,
    HumanApprovalDecision,
    KnowledgeRetrievalResult,
    LoanRetrievalResult,
    QualityGateResult,
    ResponseDraft,
    VerifiedLoanFacts,
)

WorkflowStatusType = Literal[
    "PENDING",
    "RUNNING",
    "PENDING_APPROVAL",
    "APPROVED",
    "REJECTED",
    "COMPLETED",
    "FAILED_VALIDATION",
    "FAILED_LOAN_NOT_FOUND",
    "FAILED_RETRIEVAL",
    "FAILED_LLM",
    "FAILED_QUALITY_GATE",
    "FAILED_ERROR",
]

ApprovalStatusType = Literal[
    "not_started",
    "pending_approval",
    "approved",
    "rejected",
    "blocked_quality_gate",
]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class Phase3WorkflowState(BaseModel):
    """Minimal, JSON-serializable state passed across LangGraph workflow nodes."""

    model_config = ConfigDict(str_strip_whitespace=False)

    workflow_run_id: str = Field(min_length=1, max_length=64)
    case_id: str = Field(max_length=128)
    enquiry_text: str = Field(max_length=4000)
    validation_status: Literal["pending", "valid", "invalid"] = "pending"
    loan_retrieval_result: LoanRetrievalResult | None = None
    verified_facts: VerifiedLoanFacts | None = None
    knowledge_retrieval_result: KnowledgeRetrievalResult | None = None
    classification_result: ClassificationResult | None = None
    case_analysis_result: CaseAnalysisResult | None = None
    response_draft: ResponseDraft | None = None
    quality_gate_result: QualityGateResult | None = None
    model_name: str | None = None
    approval_status: ApprovalStatusType = "not_started"
    approval_decision: HumanApprovalDecision | None = None
    reviewer_id: str | None = None
    reviewer_comments: str | None = None
    original_draft_text: str | None = None
    edited_draft_text: str | None = None
    approved_draft_text: str | None = None
    approval_timestamp: str | None = None
    approval_attempt: int = 0
    pending_approval: bool = False
    approval_history: list[ApprovalHistoryEntry] = Field(default_factory=list)
    workflow_status: WorkflowStatusType = "PENDING"
    error_message: str | None = None
    workflow_summary: str | None = None
    executed_nodes: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    completed_at: str | None = None


WorkflowExecutionState = Phase3WorkflowState
