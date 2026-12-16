"""Tests for Phase 1 Pydantic schemas and synthetic dataset contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from schemas.workflow_schemas import (
    CaseAnalysisResult,
    ClassificationResult,
    CustomerEnquiryInput,
    EvidenceItem,
    HumanApprovalDecision,
    IssueCategory,
    KnowledgeDocument,
    ResponseDraft,
    SyntheticLoanRecord,
    WorkflowLifecycleState,
    WorkflowState,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_customer_enquiry_input_valid_and_normalized() -> None:
    enquiry = CustomerEnquiryInput(
        run_id="run_test_001",
        case_id="  case-010 ",
        customer_message="  I paid my instalment, but it still shows overdue.  ",
    )
    assert enquiry.case_id == "CASE-010"
    assert enquiry.customer_message == "I paid my instalment, but it still shows overdue."
    assert enquiry.requested_language == "en"


@pytest.mark.parametrize(
    ("case_id", "message"),
    [
        ("", "Valid customer message text."),
        ("   ", "Valid customer message text."),
        ("CASE 010", "Valid customer message text."),
        ("CASE-010", ""),
        ("CASE-010", "   "),
        ("CASE-010", "hi"),
        ("CASE-010", "!!!!!"),
    ],
)
def test_customer_enquiry_input_rejects_invalid_values(case_id: str, message: str) -> None:
    with pytest.raises(ValidationError):
        CustomerEnquiryInput(case_id=case_id, customer_message=message)


def test_synthetic_loan_record_valid_with_alias() -> None:
    record = SyntheticLoanRecord(
        case_id="CASE-099",
        synthetic_customer_id="CUST-SYN-099",
        synthetic_loan_id="LOAN-SYN-099",
        product_type="Personal Loan",
        principal_amount=100000.0,
        outstanding_balance=45000.0,
        EMI_amount=4500.0,
        due_date="2026-12-15",
        payment_status="pending",
        last_payment_date="2026-11-15",
        masked_reference=None,
        record_updated_at="2026-12-10T10:00:00Z",
    )
    assert record.emi_amount == 4500.0
    assert record.is_synthetic is True


def test_synthetic_loan_record_rejects_invalid_bounds() -> None:
    base_payload = {
        "case_id": "CASE-099",
        "synthetic_customer_id": "CUST-SYN-099",
        "synthetic_loan_id": "LOAN-SYN-099",
        "product_type": "Personal Loan",
        "principal_amount": 5000.0,
        "outstanding_balance": 2000.0,
        "emi_amount": 6000.0,
        "due_date": "2026-12-15",
        "payment_status": "pending",
        "record_updated_at": "2026-12-10T10:00:00Z",
    }
    with pytest.raises(ValidationError):
        SyntheticLoanRecord.model_validate(base_payload)

    bad_synthetic = {**base_payload, "emi_amount": 500.0, "is_synthetic": False}
    with pytest.raises(ValidationError):
        SyntheticLoanRecord.model_validate(bad_synthetic)

    bad_case = {**base_payload, "emi_amount": 500.0, "case_id": "BAD-1"}
    with pytest.raises(ValidationError):
        SyntheticLoanRecord.model_validate(bad_case)


def test_workflow_node_and_approval_schemas() -> None:
    classification = ClassificationResult(
        issue_category=IssueCategory.OVERDUE_DISPUTE,
        rationale="Customer disputes overdue status without a posted reference.",
        confidence=0.88,
        urgency="medium",
        missing_details=["payment_reference"],
    )
    analysis = CaseAnalysisResult(
        issue_category=IssueCategory.OVERDUE_DISPUTE,
        summary="Loan shows pending with no masked reference.",
        evidence=[EvidenceItem(source_id="CASE-010", fact="payment_status=pending")],
        discrepancy_identified="Customer claims paid; ledger shows pending.",
        missing_information=["Verified payment reference"],
        recommended_next_step="Request reference and route to human review.",
    )
    draft = ResponseDraft(
        draft_text="Your record currently shows pending. Please share your payment reference.",
        citations=["CASE-010", "FAQ-PAY-004"],
    )
    state = WorkflowState(
        run_id="run_001",
        case_id="CASE-010",
        customer_message="I paid my instalment, but it still shows overdue.",
        current_state=WorkflowLifecycleState.REVIEW_REQUIRED,
        classification=classification,
        analysis=analysis,
        draft=draft,
    )
    assert state.current_state == WorkflowLifecycleState.REVIEW_REQUIRED

    with pytest.raises(ValidationError):
        HumanApprovalDecision(run_id="run_001", decision="edit_and_resubmit")

    decision = HumanApprovalDecision(run_id="run_001", decision="approve")
    assert decision.decision == "approve"


def test_synthetic_datasets_conform_to_schemas_and_counts() -> None:
    loans_raw = json.loads((PROJECT_ROOT / "data" / "synthetic_loans.json").read_text(encoding="utf-8"))
    assert 20 <= len(loans_raw) <= 40
    loans = [SyntheticLoanRecord.model_validate(item) for item in loans_raw]
    assert len({r.case_id for r in loans}) == len(loans)
    assert len({r.synthetic_customer_id for r in loans}) == len(loans)
    assert len({r.synthetic_loan_id for r in loans}) == len(loans)

    kb_raw = json.loads(
        (PROJECT_ROOT / "data" / "knowledge_base" / "faq_policies.json").read_text(encoding="utf-8")
    )
    assert 20 <= len(kb_raw) <= 30
    docs = [KnowledgeDocument.model_validate(item) for item in kb_raw]
    assert len({d.source_id for d in docs}) == len(docs)

    enquiries = json.loads((PROJECT_ROOT / "data" / "test_enquiries.json").read_text(encoding="utf-8"))
    assert len(enquiries) >= 30
    case_types = {item["case_type"] for item in enquiries}
    assert {"normal", "ambiguous", "missing_information", "out_of_scope"}.issubset(case_types)
    valid_categories = {c.value for c in IssueCategory}
    for item in enquiries:
        assert item["expected_category"] in valid_categories
