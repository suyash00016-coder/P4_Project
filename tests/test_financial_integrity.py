"""Regression tests for Phase 8D deterministic financial fact integrity controls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from database.db import DEFAULT_LOANS_PATH, list_audit_events, seed_synthetic_loans
from llm.ollama_client import OllamaClient, OllamaConfig
from llm.prompts import build_drafting_messages
from retrieval.knowledge_retriever import DEFAULT_KB_PATH, retrieve_knowledge
from retrieval.loan_retriever import retrieve_loan
from schemas.financial_facts import build_verified_loan_facts, format_verified_facts_for_prompt
from schemas.workflow_schemas import (
    CaseAnalysisResult,
    ClassificationResult,
    EvidenceItem,
    IssueCategory,
    ResponseDraft,
)
from workflow.financial_facts import summarize_fact_validation, validate_draft_financial_facts
from workflow.graph import get_pending_workflow_state, resume_approval_workflow, run_workflow
from workflow.quality_gate import evaluate_draft_quality


class _FakeSDK:
    """Deterministic fake Ollama SDK for checkpoint and approval tests."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"message": {"content": self._responses.pop(0)}}


@pytest.fixture()
def seeded_env(tmp_path: Path) -> tuple[Path, Path]:
    app_db = tmp_path / "p8d_app.db"
    cp_db = tmp_path / "p8d_cp.db"
    seed_synthetic_loans(db_path=app_db, json_path=DEFAULT_LOANS_PATH)
    return app_db, cp_db


# ---------------------------------------------------------------------------
# 1 & 2. Verified Facts + Wrong-Field Attribution Detection
# ---------------------------------------------------------------------------


def test_verified_facts_construction_and_prompt_labels(seeded_env: tuple[Path, Path]) -> None:
    app_db, _ = seeded_env
    loan = retrieve_loan("CASE-001", db_path=app_db).record
    assert loan is not None

    facts = build_verified_loan_facts(loan)
    assert facts.source_id == "LOAN-CASE-001"
    assert facts.facts["emi_amount"].raw_value == 5250.0
    assert facts.facts["outstanding_balance"].raw_value == 92500.0
    assert facts.facts["last_payment_date"].raw_value == "2026-12-04"
    assert str(facts.facts["record_updated_at"].raw_value).startswith("2026-12-05")
    assert facts.facts["masked_reference"].raw_value == "SYN-TXN-1041"

    prompt_str = format_verified_facts_for_prompt(facts)
    assert "emi_amount (monthly instalment)" in prompt_str
    assert "outstanding_balance (total remaining loan balance)" in prompt_str
    assert "last_payment_date (date of last payment)" in prompt_str


def test_emi_and_outstanding_balance_not_confused(seeded_env: tuple[Path, Path]) -> None:
    app_db, _ = seeded_env

    # Case A regression: claiming remaining outstanding_balance 92500 was paid.
    case_001 = retrieve_loan("CASE-001", db_path=app_db).record
    assert case_001 is not None
    facts_001 = build_verified_loan_facts(case_001)
    bad_case_a = (
        "The outstanding balance of 92500.0 was paid on 2026-12-04. "
        "Your monthly EMI is 5,250.00."
    )
    res_a = validate_draft_financial_facts(bad_case_a, facts_001)
    assert res_a.passed is False
    assert any(c.status == "wrong_field_attribution" for c in res_a.checks)

    # Case E regression: saying outstanding balance is "due on December 7, 2026" instead of EMI.
    case_002 = retrieve_loan("CASE-002", db_path=app_db).record
    assert case_002 is not None
    facts_002 = build_verified_loan_facts(case_002)
    bad_case_e = (
        "The synthetic loan record indicates an outstanding balance of 310,400.00 due on December 7, 2026. "
        "Please provide your payment reference for verification."
    )
    res_e = validate_draft_financial_facts(bad_case_e, facts_002)
    assert res_e.passed is False
    assert any(c.status == "wrong_field_attribution" for c in res_e.checks)

    # Swapping values directly ("monthly EMI of 310,400.00")
    swapped_emi = "Your scheduled monthly EMI of 310,400.00 is currently overdue."
    res_swap = validate_draft_financial_facts(swapped_emi, facts_002)
    assert res_swap.passed is False
    assert res_swap.checks[0].status == "wrong_field_attribution"


def test_payment_date_and_record_update_date_not_confused(seeded_env: tuple[Path, Path]) -> None:
    app_db, _ = seeded_env
    # Case H regression: CASE-017 has last_payment_date=2026-11-06, record_updated_at=2026-12-14.
    case_017 = retrieve_loan("CASE-017", db_path=app_db).record
    assert case_017 is not None
    facts_017 = build_verified_loan_facts(case_017)

    bad_date_swap = (
        "Your loan record was last updated on November 6th, 2026, and your payment status is overdue. "
        "Further investigation is required to review the bounce fee."
    )
    res_swap = validate_draft_financial_facts(bad_date_swap, facts_017)
    assert res_swap.passed is False
    assert any(
        c.claim_type == "record_updated_at" and c.status == "wrong_field_attribution"
        for c in res_swap.checks
    )

    # Unattributed external date not present in record is conservatively blocked.
    fabricated_date = "Your record reflects an activity date of October 19, 2026 pending verification."
    res_unknown_date = validate_draft_financial_facts(fabricated_date, facts_017)
    assert res_unknown_date.passed is False
    assert any(c.status == "unverifiable_conservatively_blocked" for c in res_unknown_date.checks)


# ---------------------------------------------------------------------------
# 3, 4, 5, 6 & 7. Confirmations, Refs, Valid Facts, Missing Fields, Conservatives
# ---------------------------------------------------------------------------


def test_unsupported_payment_confirmation_and_ref_rejected(seeded_env: tuple[Path, Path]) -> None:
    app_db, _ = seeded_env
    loan_res = retrieve_loan("CASE-010", db_path=app_db)
    kb_res = retrieve_knowledge("I paid my instalment, but it still shows overdue.", kb_path=DEFAULT_KB_PATH)
    cls_res = ClassificationResult(
        issue_category=IssueCategory.OVERDUE_DISPUTE,
        rationale="Customer disputes status.",
        confidence=0.9,
    )
    ana_res = CaseAnalysisResult(
        issue_category=IssueCategory.OVERDUE_DISPUTE,
        summary="Record pending without reference.",
        evidence=[EvidenceItem(source_id="LOAN-CASE-010", fact="payment_status=pending")],
        missing_information=["Transaction reference"],
        recommended_next_step="Ask for transaction reference.",
    )

    unverified_confirm = ResponseDraft(
        draft_text="Your payment has been received and settled under reference SYN-TXN-9999. Further review pending.",
        citations=["LOAN-CASE-010", "FAQ-PAY-004"],
    )
    gate = evaluate_draft_quality(loan_res, kb_res, cls_res, ana_res, unverified_confirm)
    assert gate.passed is False
    assert gate.fact_validation is not None
    assert any(c.status == "not_in_record" and c.claim_type == "masked_reference" for c in gate.fact_validation.checks)
    assert any(c.claim_type == "payment_confirmation" for c in gate.fact_validation.checks)


def test_correct_verified_facts_accepted_and_prompt_formatted(seeded_env: tuple[Path, Path]) -> None:
    app_db, _ = seeded_env
    loan_res = retrieve_loan("CASE-001", db_path=app_db)
    assert loan_res.record is not None
    facts = build_verified_loan_facts(loan_res.record)
    kb_res = retrieve_knowledge("confirm December instalment personal loan", kb_path=DEFAULT_KB_PATH)
    cls_res = ClassificationResult(
        issue_category=IssueCategory.PAYMENT_STATUS_QUERY,
        rationale="Paid query.",
        confidence=0.92,
    )
    ana_res = CaseAnalysisResult(
        issue_category=IssueCategory.PAYMENT_STATUS_QUERY,
        summary="Paid EMI recorded.",
        evidence=[EvidenceItem(source_id="LOAN-CASE-001", fact="emi_amount=5250.0, payment_status=paid")],
        missing_information=[],
        recommended_next_step="Confirm recorded status.",
    )

    draft_msgs = build_drafting_messages("Confirm payment", loan_res.record, kb_res, cls_res, ana_res, facts)
    assert "Authoritative Verified Financial Facts" in draft_msgs[1]["content"]

    valid_draft = ResponseDraft(
        draft_text=(
            "Your synthetic loan record shows payment status as paid for your scheduled monthly "
            "instalment of 5,250.00 under reference SYN-TXN-1041, with a remaining outstanding "
            "balance of 92,500.00 and record last updated on 2026-12-05."
        ),
        citations=["LOAN-CASE-001", "FAQ-PAY-001"],
    )
    gate = evaluate_draft_quality(loan_res, kb_res, cls_res, ana_res, valid_draft, verified_facts=facts)
    assert gate.passed is True
    assert gate.fact_validation is not None and gate.fact_validation.passed is True
    counts = summarize_fact_validation(gate.fact_validation)
    assert counts["valid_attributed"] >= 4
    assert counts["wrong_field_attribution"] == 0
    assert counts["not_in_record"] == 0


def test_missing_fields_and_conservative_clarification_phrases(seeded_env: tuple[Path, Path]) -> None:
    app_db, _ = seeded_env
    loan_res = retrieve_loan("CASE-010", db_path=app_db)  # masked_reference is None
    kb_res = retrieve_knowledge("bounce fee paid manually", kb_path=DEFAULT_KB_PATH)
    cls_res = ClassificationResult(
        issue_category=IssueCategory.OVERDUE_DISPUTE,
        rationale="Missing reference.",
        confidence=0.85,
        missing_details=["payment_reference"],
    )
    ana_res = CaseAnalysisResult(
        issue_category=IssueCategory.OVERDUE_DISPUTE,
        summary="Missing reference on CASE-010.",
        evidence=[EvidenceItem(source_id="LOAN-CASE-010", fact="masked_reference=null")],
        missing_information=["Transaction reference ID"],
        recommended_next_step="Ask for details.",
    )

    # All four newly supported conservative phrases pass cleanly when facts are accurate.
    for phrase in (
        "Further investigation is required before confirming this fee.",
        "We need additional information regarding your bank transfer.",
        "We cannot confirm this yet from the synthetic loan record.",
        "Please provide supporting details so an agent can check.",
    ):
        draft = ResponseDraft(
            draft_text=f"Your synthetic loan record shows payment status as overdue. {phrase}",
            citations=["LOAN-CASE-010"],
        ) if "overdue" in phrase else ResponseDraft(
            draft_text=f"Your synthetic loan record currently shows pending status. {phrase}",
            citations=["LOAN-CASE-010"],
        )
        # Note CASE-010 is pending, so test with pending wording:
        draft_pending = ResponseDraft(
            draft_text=f"Your synthetic loan record currently shows payment status as pending. {phrase}",
            citations=["LOAN-CASE-010"],
        )
        gate = evaluate_draft_quality(loan_res, kb_res, cls_res, ana_res, draft_pending)
        assert gate.passed is True, f"Expected conservative phrase to pass: {phrase} -> {gate.failure_reasons}"

    # Non-conservative dismissal on a record with missing fields still fails.
    dismissive = ResponseDraft(
        draft_text="Everything on your account looks completely settled with no issues.",
        citations=["LOAN-CASE-010"],
    )
    bad_gate = evaluate_draft_quality(loan_res, kb_res, cls_res, ana_res, dismissive)
    assert bad_gate.passed is False


# ---------------------------------------------------------------------------
# 8, 9 & 10. Mandatory Human Approval, Edit Revalidation & Checkpoint Recovery
# ---------------------------------------------------------------------------


def test_mandatory_approval_edit_fact_revalidation_and_checkpoint_recovery(
    seeded_env: tuple[Path, Path],
) -> None:
    app_db, cp_db = seeded_env
    sdk = _FakeSDK(
        [
            json.dumps(
                {
                    "issue_category": "overdue_dispute",
                    "rationale": "Disputed status.",
                    "confidence": 0.9,
                    "urgency": "medium",
                    "missing_details": ["payment_reference"],
                }
            ),
            json.dumps(
                {
                    "issue_category": "overdue_dispute",
                    "summary": "CASE-010 pending without reference.",
                    "evidence": [
                        {"source_id": "LOAN-CASE-010", "fact": "payment_status=pending, emi_amount=6200.0"},
                        {"source_id": "FAQ-PAY-004", "fact": "Request reference for reconciliation."},
                    ],
                    "discrepancy_identified": "Claimed paid vs pending.",
                    "missing_information": ["Transaction reference"],
                    "recommended_next_step": "Request reference and pause.",
                    "requires_human_review": True,
                }
            ),
            json.dumps(
                {
                    "draft_text": (
                        "Your synthetic loan record shows payment status as pending for your scheduled "
                        "monthly instalment of 6,200.00. We cannot confirm this yet, so please provide "
                        "your transaction reference and payment date."
                    ),
                    "citations": ["LOAN-CASE-010", "FAQ-PAY-004"],
                    "unsupported_claims": [],
                    "approval_status": "pending",
                }
            ),
        ]
    )
    client = OllamaClient(OllamaConfig(model="gemma3:4b"), client=sdk)

    # Starts run -> verified_facts populated -> pauses at PENDING_APPROVAL (approval remains mandatory).
    paused = run_workflow(
        "CASE-010",
        "I paid my instalment, but it still shows overdue.",
        db_path=app_db,
        kb_path=DEFAULT_KB_PATH,
        enable_llm=True,
        llm_client=client,
        enable_approval=True,
        checkpoint_db_path=cp_db,
    )
    assert paused.workflow_status == "PENDING_APPROVAL"
    assert paused.verified_facts is not None
    assert paused.verified_facts.facts["emi_amount"].raw_value == 6200.0
    assert paused.quality_gate_result is not None
    assert paused.quality_gate_result.passed is True
    assert paused.quality_gate_result.fact_validation is not None
    assert paused.quality_gate_result.fact_validation.passed is True

    # Reload from checkpoint (simulating app restart) before resuming -> zero extra LLM calls.
    reloaded = get_pending_workflow_state(
        paused.workflow_run_id,
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )
    assert reloaded is not None
    assert reloaded.verified_facts is not None
    assert len(sdk.calls) == 3

    # Reviewer introduces a wrong-field attribution during edit_and_resubmit -> Quality Gate blocks it!
    bad_edit = resume_approval_workflow(
        paused.workflow_run_id,
        {
            "run_id": paused.workflow_run_id,
            "decision": "edit_and_resubmit",
            "edited_draft_text": (
                "The outstanding balance of 112,000.00 was paid on December 5, 2026. "
                "Please provide your payment reference for further investigation."
            ),
        },
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )
    assert bad_edit.workflow_status == "FAILED_QUALITY_GATE"
    assert bad_edit.approval_status == "blocked_quality_gate"
    assert len(sdk.calls) == 3
    events = [e["event_type"] for e in list_audit_events(paused.workflow_run_id, db_path=app_db)]
    assert "EDITED_DRAFT_REVALIDATED" in events
    assert "QUALITY_GATE_FAILED" in events
