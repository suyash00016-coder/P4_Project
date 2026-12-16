"""Comprehensive Phase 5 tests for LangGraph interrupt, checkpointing, and approval enforcement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from database.db import (
    DEFAULT_LOANS_PATH,
    get_connection,
    get_workflow_run,
    list_audit_events,
    seed_synthetic_loans,
)
from llm.ollama_client import OllamaClient, OllamaConfig
from retrieval.knowledge_retriever import DEFAULT_KB_PATH, retrieve_knowledge
from retrieval.loan_retriever import retrieve_loan
from schemas.workflow_schemas import (
    CaseAnalysisResult,
    ClassificationResult,
    QualityGateResult,
    ResponseDraft,
)
from workflow.graph import (
    get_pending_workflow_state,
    list_pending_workflow_runs,
    resume_approval_workflow,
    run_workflow,
)
from workflow.nodes import create_workflow_nodes
from workflow.state import Phase3WorkflowState

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class FakeRawOllamaSDK:
    """Deterministic fake Ollama SDK counting exact LLM calls."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"message": {"content": self._responses.pop(0)}}


def _make_llm_responses() -> list[str]:
    cls_json = json.dumps(
        {
            "issue_category": "overdue_dispute",
            "rationale": "Customer states paid while record shows pending without reference.",
            "confidence": 0.91,
            "urgency": "medium",
            "missing_details": ["payment_reference", "payment_date"],
        }
    )
    ana_json = json.dumps(
        {
            "issue_category": "overdue_dispute",
            "summary": "Synthetic record shows pending with missing masked reference.",
            "evidence": [
                {"source_id": "LOAN-CASE-010", "fact": "payment_status=pending"},
                {"source_id": "FAQ-PAY-004", "fact": "Request transaction reference and date."},
            ],
            "discrepancy_identified": "Customer claims paid; loan record shows pending.",
            "missing_information": ["Transaction reference number", "Payment date"],
            "recommended_next_step": "Request payment reference for human verification.",
            "requires_human_review": True,
        }
    )
    drf_json = json.dumps(
        {
            "draft_text": (
                "Our synthetic loan record currently shows your instalment as pending without a "
                "posted payment reference. Please provide your transaction reference number and "
                "payment date so our support team can verify it."
            ),
            "citations": ["LOAN-CASE-010", "FAQ-PAY-004"],
            "unsupported_claims": [],
            "approval_status": "pending",
        }
    )
    return [cls_json, ana_json, drf_json]


@pytest.fixture()
def phase5_env(tmp_path: Path) -> tuple[Path, Path]:
    """Return isolated (app_db_path, checkpoint_db_path) with seeded synthetic loans."""
    app_db = tmp_path / "phase5_app.db"
    cp_db = tmp_path / "phase5_checkpoints.db"
    seed_synthetic_loans(db_path=app_db, json_path=DEFAULT_LOANS_PATH)
    return app_db, cp_db


def _start_paused_run(
    app_db: Path,
    cp_db: Path,
    run_id: str | None = None,
) -> tuple[Phase3WorkflowState, FakeRawOllamaSDK]:
    sdk = FakeRawOllamaSDK(_make_llm_responses())
    client = OllamaClient(config=OllamaConfig(model="gemma3:4b"), client=sdk)
    state = run_workflow(
        case_id="CASE-010",
        enquiry_text="I paid my instalment, but it still shows overdue.",
        workflow_run_id=run_id,
        db_path=app_db,
        kb_path=DEFAULT_KB_PATH,
        enable_llm=True,
        llm_client=client,
        enable_approval=True,
        checkpoint_db_path=cp_db,
    )
    return state, sdk


# ---------------------------------------------------------------------------
# Interrupt, Checkpoint Persistence, and Restart Survival
# ---------------------------------------------------------------------------


def test_workflow_pauses_at_approval_and_persists_checkpoint(phase5_env: tuple[Path, Path]) -> None:
    app_db, cp_db = phase5_env
    paused, sdk = _start_paused_run(app_db, cp_db)

    assert paused.workflow_status == "PENDING_APPROVAL"
    assert paused.approval_status == "pending_approval"
    assert paused.pending_approval is True
    assert paused.approval_attempt == 1
    assert paused.original_draft_text is not None
    assert paused.approved_draft_text is None
    assert cp_db.exists()
    assert len(sdk.calls) == 3

    run_row = get_workflow_run(paused.workflow_run_id, db_path=app_db)
    assert run_row is not None
    assert run_row["current_state"] == "PENDING_APPROVAL"
    assert run_row["approval_status"] == "pending_approval"
    assert run_row["original_draft_text"] == paused.original_draft_text

    pending = list_pending_workflow_runs(db_path=app_db)
    assert [r["run_id"] for r in pending] == [paused.workflow_run_id]

    events = list_audit_events(paused.workflow_run_id, db_path=app_db)
    event_types = [e["event_type"] for e in events]
    assert "APPROVAL_REQUESTED" in event_types
    assert "APPROVAL_PAUSED" in event_types


def test_pending_workflow_survives_restart_without_reexecuting_llm(
    phase5_env: tuple[Path, Path],
) -> None:
    app_db, cp_db = phase5_env
    paused, sdk = _start_paused_run(app_db, cp_db)
    assert len(sdk.calls) == 3

    # Simulate application restart: inspect state from disk checkpoint and resume
    # with llm_client=None (zero LLM calls possible during resume).
    reloaded = get_pending_workflow_state(
        paused.workflow_run_id,
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )
    assert reloaded is not None
    assert reloaded.workflow_run_id == paused.workflow_run_id
    assert reloaded.pending_approval is True

    resumed = resume_approval_workflow(
        paused.workflow_run_id,
        {
            "run_id": paused.workflow_run_id,
            "decision": "approve",
            "reviewer_id": "operator_local",
            "reviewer_notes": "Verified after restart.",
        },
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
        llm_client=None,
    )
    assert resumed.workflow_run_id == paused.workflow_run_id
    assert resumed.workflow_status == "APPROVED"
    assert resumed.approval_status == "approved"
    assert len(sdk.calls) == 3  # Previous LLM nodes were NOT re-executed.


# ---------------------------------------------------------------------------
# Approve & Reject Lifecycle
# ---------------------------------------------------------------------------


def test_explicit_approve_sets_status_timestamp_and_audit(phase5_env: tuple[Path, Path]) -> None:
    app_db, cp_db = phase5_env
    paused, _ = _start_paused_run(app_db, cp_db)

    approved = resume_approval_workflow(
        paused.workflow_run_id,
        {
            "run_id": paused.workflow_run_id,
            "decision": "approve",
            "reviewer_id": "reviewer_alice",
            "reviewer_notes": "Accurate and grounded.",
        },
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )

    assert approved.workflow_status == "APPROVED"
    assert approved.approval_status == "approved"
    assert approved.pending_approval is False
    assert approved.approval_timestamp is not None
    assert approved.approved_draft_text == paused.original_draft_text
    assert approved.reviewer_id == "reviewer_alice"

    run_row = get_workflow_run(paused.workflow_run_id, db_path=app_db)
    assert run_row is not None
    assert run_row["current_state"] == "APPROVED"
    assert run_row["approval_status"] == "approved"
    assert run_row["approval_timestamp"] == approved.approval_timestamp

    events = list_audit_events(paused.workflow_run_id, db_path=app_db)
    event_types = [e["event_type"] for e in events]
    assert "DRAFT_APPROVED" in event_types
    assert "WORKFLOW_FINALIZED" in event_types


def test_explicit_reject_records_reason_and_cannot_subsequently_approve(
    phase5_env: tuple[Path, Path],
) -> None:
    app_db, cp_db = phase5_env
    paused, _ = _start_paused_run(app_db, cp_db)

    # Rejection without reason is rejected
    with pytest.raises(ValueError, match="Rejection reason"):
        resume_approval_workflow(
            paused.workflow_run_id,
            {
                "run_id": paused.workflow_run_id,
                "decision": "reject",
                "reviewer_id": "reviewer_bob",
                "reviewer_notes": "   ",
            },
            db_path=app_db,
            checkpoint_db_path=cp_db,
            kb_path=DEFAULT_KB_PATH,
        )

    rejected = resume_approval_workflow(
        paused.workflow_run_id,
        {
            "run_id": paused.workflow_run_id,
            "decision": "reject",
            "reviewer_id": "reviewer_bob",
            "reviewer_notes": "Needs escalation review first.",
        },
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )

    assert rejected.workflow_status == "REJECTED"
    assert rejected.approval_status == "rejected"
    assert rejected.approved_draft_text is None
    assert rejected.reviewer_comments == "Needs escalation review first."

    run_row = get_workflow_run(paused.workflow_run_id, db_path=app_db)
    assert run_row is not None
    assert run_row["current_state"] == "REJECTED"
    assert run_row["reviewer_comments"] == "Needs escalation review first."

    events = list_audit_events(paused.workflow_run_id, db_path=app_db)
    assert "DRAFT_REJECTED" in [e["event_type"] for e in events]

    # Attempting to approve a rejected run fails deterministically
    with pytest.raises(ValueError, match="not pending approval"):
        resume_approval_workflow(
            paused.workflow_run_id,
            {"run_id": paused.workflow_run_id, "decision": "approve"},
            db_path=app_db,
            checkpoint_db_path=cp_db,
            kb_path=DEFAULT_KB_PATH,
        )


# ---------------------------------------------------------------------------
# Edit and Resubmit Lifecycle
# ---------------------------------------------------------------------------


def test_edit_and_resubmit_revalidates_preserves_original_and_requires_second_approval(
    phase5_env: tuple[Path, Path],
) -> None:
    app_db, cp_db = phase5_env
    paused, sdk = _start_paused_run(app_db, cp_db)
    original_text = paused.original_draft_text

    valid_edited_text = (
        "Our synthetic loan record shows your December instalment is currently pending "
        "without a posted reference. Please share your payment reference number and payment "
        "date so a human reviewer can verify it."
    )

    after_edit = resume_approval_workflow(
        paused.workflow_run_id,
        {
            "run_id": paused.workflow_run_id,
            "decision": "edit_and_resubmit",
            "reviewer_id": "operator_local",
            "reviewer_notes": "Clarified December instalment wording.",
            "edited_draft_text": valid_edited_text,
        },
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )

    # Must pause again—never auto-approve an edited draft.
    assert after_edit.workflow_status == "PENDING_APPROVAL"
    assert after_edit.approval_status == "pending_approval"
    assert after_edit.pending_approval is True
    assert after_edit.approval_attempt == 2
    assert after_edit.original_draft_text == original_text
    assert after_edit.edited_draft_text == valid_edited_text
    assert after_edit.approved_draft_text is None
    assert after_edit.approval_decision is None
    assert len(sdk.calls) == 3

    # Now explicitly approve the edited draft.
    final_approved = resume_approval_workflow(
        paused.workflow_run_id,
        {
            "run_id": paused.workflow_run_id,
            "decision": "approve",
            "reviewer_id": "operator_local",
            "reviewer_notes": "Approved after quality gate re-check.",
        },
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )
    assert final_approved.workflow_status == "APPROVED"
    assert final_approved.approval_status == "approved"
    assert final_approved.original_draft_text == original_text
    assert final_approved.edited_draft_text == valid_edited_text
    assert final_approved.approved_draft_text == valid_edited_text
    assert len(final_approved.approval_history) == 2

    events = list_audit_events(paused.workflow_run_id, db_path=app_db)
    event_types = [e["event_type"] for e in events]
    assert "DRAFT_EDITED" in event_types
    assert "APPROVAL_RESUBMITTED" in event_types
    assert "EDITED_DRAFT_REVALIDATED" in event_types
    assert "DRAFT_APPROVED" in event_types


def test_invalid_edited_draft_is_blocked_by_quality_gate(
    phase5_env: tuple[Path, Path],
) -> None:
    app_db, cp_db = phase5_env
    paused, _ = _start_paused_run(app_db, cp_db)

    # Empty edited draft rejected immediately
    with pytest.raises((ValidationError, ValueError)):
        resume_approval_workflow(
            paused.workflow_run_id,
            {
                "run_id": paused.workflow_run_id,
                "decision": "edit_and_resubmit",
                "reviewer_id": "operator_local",
                "edited_draft_text": "   ",
            },
            db_path=app_db,
            checkpoint_db_path=cp_db,
            kb_path=DEFAULT_KB_PATH,
        )

    # Edited draft making unsupported payment confirmation fails quality gate
    blocked = resume_approval_workflow(
        paused.workflow_run_id,
        {
            "run_id": paused.workflow_run_id,
            "decision": "edit_and_resubmit",
            "reviewer_id": "operator_local",
            "edited_draft_text": "Your payment has been received and we have waived all fees.",
        },
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )
    assert blocked.workflow_status == "FAILED_QUALITY_GATE"
    assert blocked.approval_status == "blocked_quality_gate"
    assert blocked.approved_draft_text is None

    with pytest.raises(ValueError, match="not pending approval"):
        resume_approval_workflow(
            paused.workflow_run_id,
            {"run_id": paused.workflow_run_id, "decision": "approve"},
            db_path=app_db,
            checkpoint_db_path=cp_db,
            kb_path=DEFAULT_KB_PATH,
        )


# ---------------------------------------------------------------------------
# Security, Anti-Bypass, and Integrity Tests
# ---------------------------------------------------------------------------


def test_cross_run_fabricated_decision_and_db_tampering_blocked(
    phase5_env: tuple[Path, Path],
) -> None:
    app_db, cp_db = phase5_env
    run_a, _ = _start_paused_run(app_db, cp_db, run_id="run_p5_aaa")
    run_b, _ = _start_paused_run(app_db, cp_db, run_id="run_p5_bbb")

    # Cross-run approval rejected
    with pytest.raises(ValueError, match="Cross-run approval rejected"):
        resume_approval_workflow(
            run_a.workflow_run_id,
            {"run_id": run_b.workflow_run_id, "decision": "approve"},
            db_path=app_db,
            checkpoint_db_path=cp_db,
            kb_path=DEFAULT_KB_PATH,
        )

    # Fabricated decision rejected
    with pytest.raises(ValidationError):
        resume_approval_workflow(
            run_a.workflow_run_id,
            {"run_id": run_a.workflow_run_id, "decision": "auto_approve"},
            db_path=app_db,
            checkpoint_db_path=cp_db,
            kb_path=DEFAULT_KB_PATH,
        )

    # Direct DB tampering: even if someone forces current_state='PENDING_APPROVAL' after
    # run_b is rejected, checkpoint has no active interrupt so resume fails.
    resume_approval_workflow(
        run_b.workflow_run_id,
        {
            "run_id": run_b.workflow_run_id,
            "decision": "reject",
            "reviewer_notes": "Rejected for test.",
        },
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )
    with get_connection(app_db) as conn:
        conn.execute(
            "UPDATE workflow_runs SET current_state = 'PENDING_APPROVAL' WHERE run_id = ?;",
            (run_b.workflow_run_id,),
        )
        conn.commit()
    with pytest.raises(ValueError, match="no active human_approval interrupt"):
        resume_approval_workflow(
            run_b.workflow_run_id,
            {"run_id": run_b.workflow_run_id, "decision": "approve"},
            db_path=app_db,
            checkpoint_db_path=cp_db,
            kb_path=DEFAULT_KB_PATH,
        )


def test_manipulated_workflow_state_cannot_bypass_finalize_gate(
    phase5_env: tuple[Path, Path],
) -> None:
    app_db, _ = phase5_env
    nodes = create_workflow_nodes(db_path=app_db, kb_path=DEFAULT_KB_PATH, enable_approval=True)

    loan_res = retrieve_loan("CASE-010", db_path=app_db)
    kb_res = retrieve_knowledge("paid instalment overdue", kb_path=DEFAULT_KB_PATH)
    cls_res = ClassificationResult.model_validate_json(_make_llm_responses()[0])
    ana_res = CaseAnalysisResult.model_validate_json(_make_llm_responses()[1])
    drf_res = ResponseDraft.model_validate_json(_make_llm_responses()[2])
    gate_res = QualityGateResult(
        passed=True,
        failure_reasons=[],
        warnings=[],
        validated_source_ids=["LOAN-CASE-010", "FAQ-PAY-004"],
    )

    # Attacker tries to set approval_status='approved' directly in state without
    # a matching HumanApprovalDecision or approval_history.
    tampered_state = Phase3WorkflowState(
        workflow_run_id="run_p5_tamper",
        case_id="CASE-010",
        enquiry_text="I paid my instalment, but it still shows overdue.",
        validation_status="valid",
        loan_retrieval_result=loan_res,
        knowledge_retrieval_result=kb_res,
        classification_result=cls_res,
        case_analysis_result=ana_res,
        response_draft=drf_res,
        quality_gate_result=gate_res,
        approval_status="approved",
        approved_draft_text=drf_res.draft_text,
        approval_decision=None,
        workflow_status="RUNNING",
    )
    out = nodes.finalize_workflow(tampered_state)
    assert out["workflow_status"] == "FAILED_ERROR"
    assert out["approved_draft_text"] is None
    assert "Approval bypass blocked" in out["error_message"]


def test_streamlit_phase5_approval_flow_and_no_duplicate_on_rerun(
    phase5_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_db, cp_db = phase5_env
    fake_sdk = FakeRawOllamaSDK(_make_llm_responses())
    fake_client = OllamaClient(config=OllamaConfig(model="gemma3:4b"), client=fake_sdk)

    monkeypatch.setattr("app.DEFAULT_DB_PATH", app_db, raising=False)
    monkeypatch.setattr("app.DEFAULT_CHECKPOINT_DB_PATH", cp_db, raising=False)
    monkeypatch.setattr("workflow.nodes.OllamaClient", lambda *args, **kwargs: fake_client)

    # Patch module-level DB constants inside the AppTest run via workflow.graph / database.db
    monkeypatch.setattr("database.db.DEFAULT_DB_PATH", app_db)
    monkeypatch.setattr("workflow.graph.DEFAULT_DB_PATH", app_db)
    monkeypatch.setattr("workflow.graph.DEFAULT_CHECKPOINT_DB_PATH", cp_db)

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Start Phase 5 workflow -> pauses at human_approval
    at.text_area[0].input("I paid my instalment, but it still shows overdue.")
    at.checkbox[1].check()
    at.button[0].click().run()

    assert not at.exception
    assert any(m.label == "Final Workflow Status" and m.value == "PENDING_APPROVAL" for m in at.metric)
    assert any(m.label == "Approval Status" and m.value == "pending_approval" for m in at.metric)
    run_id = next(m.value for m in at.metric if m.label == "Workflow Run ID")

    # Page refresh / rerun must NOT auto-resume the paused workflow
    at.run()
    assert not at.exception
    assert any(m.label == "Final Workflow Status" and m.value == "PENDING_APPROVAL" for m in at.metric)

    # Click Approve button inside the human review form
    approve_btn = next(b for b in at.button if b.label == "Approve")
    approve_btn.click().run()
    assert not at.exception
    assert any(m.label == "Final Workflow Status" and m.value == "APPROVED" for m in at.metric)
    assert any(m.label == "Approval Status" and m.value == "approved" for m in at.metric)

    # Rerun after approval: Approve button is gone and no duplicate DRAFT_APPROVED audit events exist
    at.run()
    assert not at.exception
    assert not any(b.label == "Approve" for b in at.button)

    events = list_audit_events(run_id, db_path=app_db)
    approved_events = [e for e in events if e["event_type"] == "DRAFT_APPROVED"]
    assert len(approved_events) == 1
    assert len(fake_sdk.calls) == 3
