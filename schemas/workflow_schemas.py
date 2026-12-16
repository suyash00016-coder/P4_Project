"""Pydantic data contracts for the Agentic Financial Workflow prototype.

All data processed by these schemas is strictly synthetic and for local
educational demonstration only.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator


class IssueCategory(str, Enum):
    """Bounded enquiry/complaint categories for deterministic routing and evaluation."""

    PAYMENT_STATUS_QUERY = "payment_status_query"
    OVERDUE_DISPUTE = "overdue_dispute"
    DUE_DATE_ENQUIRY = "due_date_enquiry"
    STATEMENT_OR_RECEIPT = "statement_or_receipt"
    FEE_OR_CHARGE_QUERY = "fee_or_charge_query"
    COMPLAINT_OR_ESCALATION = "complaint_or_escalation"
    MISSING_INFORMATION = "missing_information"
    OUT_OF_SCOPE = "out_of_scope"


class WorkflowLifecycleState(str, Enum):
    """Explicit lifecycle states defined in Architecture Baseline V1.0."""

    RECEIVED = "RECEIVED"
    VALIDATED = "VALIDATED"
    CONTEXT_RETRIEVED = "CONTEXT_RETRIEVED"
    CLASSIFIED = "CLASSIFIED"
    ANALYSED = "ANALYSED"
    DRAFTED = "DRAFTED"
    QUALITY_CHECK = "QUALITY_CHECK"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    NEEDS_INFORMATION = "NEEDS_INFORMATION"
    CLOSED = "CLOSED"
    ERROR = "ERROR"


class CustomerEnquiryInput(BaseModel):
    """Validated intake payload submitted by the prototype operator."""

    model_config = ConfigDict(str_strip_whitespace=True)

    run_id: str | None = Field(default=None, min_length=1, max_length=64)
    case_id: str = Field(min_length=1, max_length=64)
    customer_message: str = Field(min_length=5, max_length=2000)
    channel: Literal["local_demo", "web_demo", "test_suite"] = "local_demo"
    requested_language: str = Field(default="en", min_length=2, max_length=10)

    @field_validator("case_id")
    @classmethod
    def validate_case_id(cls, value: str) -> str:
        """Ensure case_id contains no internal whitespace and uses normalized uppercase."""
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("case_id must be a non-empty identifier without whitespace.")
        return value.upper()

    @field_validator("customer_message")
    @classmethod
    def validate_customer_message(cls, value: str) -> str:
        """Ensure customer_message is meaningful text rather than punctuation/whitespace."""
        if not any(ch.isalnum() for ch in value):
            raise ValueError("customer_message must contain alphanumeric text.")
        return value


class SyntheticLoanRecord(BaseModel):
    """Fictional loan record stored in SQLite; never real banking data."""

    model_config = ConfigDict(str_strip_whitespace=True, populate_by_name=True)

    case_id: str = Field(min_length=1, max_length=64, pattern=r"^CASE-\d{3,}$")
    synthetic_customer_id: str = Field(min_length=1, max_length=64, pattern=r"^CUST-SYN-\d{3,}$")
    synthetic_loan_id: str = Field(min_length=1, max_length=64, pattern=r"^LOAN-SYN-\d{3,}$")
    product_type: str = Field(min_length=2, max_length=80)
    principal_amount: float = Field(gt=0)
    outstanding_balance: float = Field(ge=0)
    emi_amount: float = Field(
        gt=0,
        validation_alias=AliasChoices("emi_amount", "EMI_amount"),
    )
    due_date: date
    payment_status: Literal["paid", "pending", "overdue", "partial", "processing"]
    last_payment_date: date | None = None
    masked_reference: str | None = Field(default=None, max_length=64)
    record_updated_at: datetime
    is_synthetic: Literal[True] = True

    @model_validator(mode="after")
    def validate_payment_consistency(self) -> SyntheticLoanRecord:
        """Validate basic logical bounds on synthetic loan amounts."""
        if self.emi_amount > self.principal_amount:
            raise ValueError("emi_amount cannot exceed principal_amount.")
        if self.payment_status == "paid" and self.outstanding_balance > self.principal_amount:
            raise ValueError("outstanding_balance cannot exceed principal_amount when paid.")
        return self


class KnowledgeDocument(BaseModel):
    """Fictional FAQ/policy document entry with stable source ID and metadata."""

    model_config = ConfigDict(str_strip_whitespace=True, populate_by_name=True)

    source_id: str = Field(min_length=3, max_length=64, pattern=r"^(FAQ|POL)-[A-Z]+-\d{3,}$")
    title: str = Field(min_length=3, max_length=160)
    category: Literal[
        "payment_status",
        "due_dates",
        "statements",
        "receipts",
        "complaints",
        "escalation",
        "investigation",
        "fees_and_charges",
    ]
    text: str = Field(min_length=20, max_length=3000)
    version_date: date = Field(
        validation_alias=AliasChoices("version_date", "version/date"),
    )


class ClassificationResult(BaseModel):
    """Structured output contract for the issue classifier node."""

    model_config = ConfigDict(str_strip_whitespace=True)

    issue_category: IssueCategory
    rationale: str = Field(min_length=5, max_length=1000)
    confidence: float = Field(ge=0.0, le=1.0)
    urgency: Literal["low", "medium", "high"] = "medium"
    missing_details: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    """Single traceable evidence fact tied to a synthetic or policy source ID."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source_id: str = Field(min_length=2, max_length=64)
    fact: str = Field(min_length=3, max_length=500)


class CaseAnalysisResult(BaseModel):
    """Structured output contract for the case analysis node."""

    model_config = ConfigDict(str_strip_whitespace=True)

    issue_category: IssueCategory
    summary: str = Field(min_length=5, max_length=1000)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    discrepancy_identified: str | None = Field(default=None, max_length=500)
    missing_information: list[str] = Field(default_factory=list)
    recommended_next_step: str = Field(min_length=5, max_length=500)
    requires_human_review: bool = True


class ResponseDraft(BaseModel):
    """Structured output contract for grounded response drafting."""

    model_config = ConfigDict(str_strip_whitespace=True)

    draft_text: str = Field(min_length=5, max_length=3000)
    citations: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    approval_status: Literal["pending", "approved", "rejected", "needs_information"] = "pending"


class HumanApprovalDecision(BaseModel):
    """Explicit operator decision recorded at the human-in-the-loop gate."""

    model_config = ConfigDict(str_strip_whitespace=True)

    run_id: str = Field(min_length=1, max_length=64)
    decision: Literal["approve", "reject", "edit_and_resubmit", "request_more_information"]
    reviewer_id: str = Field(default="operator_local", min_length=1, max_length=64)
    reviewer_notes: str | None = Field(default=None, max_length=1000)
    edited_draft_text: str | None = Field(default=None, max_length=3000)
    decided_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def validate_edit_payload(self) -> HumanApprovalDecision:
        """Require edited draft text when reviewer chooses edit_and_resubmit."""
        if self.decision == "edit_and_resubmit" and not self.edited_draft_text:
            raise ValueError("edited_draft_text is required when decision is 'edit_and_resubmit'.")
        return self


class LoanRetrievalResult(BaseModel):
    """Structured result returned by the deterministic case-scoped loan retriever."""

    model_config = ConfigDict(str_strip_whitespace=True)

    case_id: str = Field(min_length=1, max_length=64)
    found: bool
    record: SyntheticLoanRecord | None = None
    source_id: str | None = None
    message: str = Field(min_length=3, max_length=500)


class KnowledgeMatch(BaseModel):
    """Single ranked FAQ/policy document match with deterministic relevance metadata."""

    model_config = ConfigDict(str_strip_whitespace=True)

    document: KnowledgeDocument
    score: float = Field(ge=0.0)
    matched_terms: list[str] = Field(default_factory=list)
    category_matched: bool = False


class KnowledgeRetrievalResult(BaseModel):
    """Structured top-K result returned by the deterministic keyword retriever."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str
    issue_category: IssueCategory | None = None
    normalized_tokens: list[str] = Field(default_factory=list)
    matches: list[KnowledgeMatch] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    has_results: bool = False
    message: str = Field(min_length=3, max_length=500)


class VerifiedFinancialFact(BaseModel):
    """Single authoritative financial fact extracted deterministically from a loan record."""

    model_config = ConfigDict(str_strip_whitespace=True)

    field_name: str = Field(min_length=1, max_length=64)
    raw_value: float | str | None = None
    formatted_value: str = Field(min_length=1, max_length=128)
    data_type: Literal["float", "date", "datetime", "string", "nullable_string"]
    source_id: str = Field(min_length=3, max_length=64)
    semantic_meaning: str = Field(min_length=5, max_length=500)


class VerifiedLoanFacts(BaseModel):
    """Complete deterministic financial fact sheet built from a SyntheticLoanRecord."""

    model_config = ConfigDict(str_strip_whitespace=True)

    case_id: str = Field(min_length=1, max_length=64)
    source_id: str = Field(min_length=3, max_length=64)
    facts: dict[str, VerifiedFinancialFact] = Field(default_factory=dict)


class FactClaimCheck(BaseModel):
    """Outcome of checking a single financial claim against VerifiedLoanFacts."""

    model_config = ConfigDict(str_strip_whitespace=True)

    claim_type: Literal[
        "emi_amount",
        "outstanding_balance",
        "principal_amount",
        "payment_status",
        "due_date",
        "last_payment_date",
        "record_updated_at",
        "masked_reference",
        "payment_confirmation",
        "generic_amount",
        "generic_date",
    ]
    excerpt: str = Field(min_length=1, max_length=300)
    claimed_value: str = Field(min_length=1, max_length=128)
    expected_field: str = Field(min_length=1, max_length=64)
    expected_value: str | None = None
    status: Literal[
        "valid_attributed",
        "wrong_field_attribution",
        "not_in_record",
        "unverifiable_conservatively_blocked",
    ]
    reason: str = Field(min_length=3, max_length=500)


class FactValidationResult(BaseModel):
    """Deterministic field-level factual integrity check across a response draft."""

    model_config = ConfigDict(str_strip_whitespace=True)

    passed: bool
    checks: list[FactClaimCheck] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class QualityGateResult(BaseModel):
    """Deterministic validation outcome for LLM-generated analysis and draft."""

    model_config = ConfigDict(str_strip_whitespace=True)

    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    validated_source_ids: list[str] = Field(default_factory=list)
    fact_validation: FactValidationResult | None = None


class ApprovalHistoryEntry(BaseModel):
    """Chronological record of a human review action in Phase 5."""

    model_config = ConfigDict(str_strip_whitespace=True)

    attempt: int = Field(ge=1)
    decision: Literal["approve", "reject", "edit_and_resubmit"]
    reviewer_id: str = Field(min_length=1, max_length=64)
    reviewer_comments: str | None = Field(default=None, max_length=1000)
    draft_text_snapshot: str = Field(min_length=1, max_length=3000)
    quality_gate_passed: bool | None = None
    timestamp: str = Field(min_length=1, max_length=64)


class WorkflowState(BaseModel):
    """Shared typed workflow state carried across LangGraph nodes."""

    model_config = ConfigDict(str_strip_whitespace=True)

    run_id: str = Field(min_length=1, max_length=64)
    case_id: str = Field(min_length=1, max_length=64)
    customer_message: str = Field(min_length=5, max_length=2000)
    channel: Literal["local_demo", "web_demo", "test_suite"] = "local_demo"
    requested_language: str = Field(default="en", min_length=2, max_length=10)
    current_state: WorkflowLifecycleState = WorkflowLifecycleState.RECEIVED
    validation_status: Literal["pending", "valid", "invalid"] = "pending"
    loan_context: SyntheticLoanRecord | None = None
    retrieved_passages: list[KnowledgeDocument] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    retrieval_scores: dict[str, float] = Field(default_factory=dict)
    classification: ClassificationResult | None = None
    analysis: CaseAnalysisResult | None = None
    draft: ResponseDraft | None = None
    quality_gate_passed: bool | None = None
    approval_decision: HumanApprovalDecision | None = None
    error_message: str | None = None
