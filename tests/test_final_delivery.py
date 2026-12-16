"""Final Phase 7 delivery tests verifying demo scenarios, docs, and hygiene."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from database.db import DEFAULT_LOANS_PATH, list_audit_events, seed_synthetic_loans
from llm.ollama_client import OllamaClient, OllamaConfig
from retrieval.knowledge_retriever import DEFAULT_KB_PATH
from workflow.graph import resume_approval_workflow, run_workflow

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _ScenarioSDK:
    """Deterministic fake Ollama SDK returning scripted JSON messages."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"message": {"content": self._responses.pop(0)}}


def _make_client(responses: list[str]) -> OllamaClient:
    return OllamaClient(config=OllamaConfig(model="gemma3:4b"), client=_ScenarioSDK(responses))


def test_required_phase7_docs_and_preserved_artifacts_exist() -> None:
    required_paths = [
        PROJECT_ROOT / "docs" / "system_architecture.md",
        PROJECT_ROOT / "docs" / "data_flow.md",
        PROJECT_ROOT / "docs" / "security_and_limitations.md",
        PROJECT_ROOT / "docs" / "demo_guide.md",
        PROJECT_ROOT / "docs" / "evaluation_summary.md",
        PROJECT_ROOT / "docs" / "human_review_worksheet.md",
        PROJECT_ROOT / "docs" / "Project_4_Final_Technical_Report.md",
        PROJECT_ROOT / "docs" / "FINAL_PROJECT_STATUS.md",
        PROJECT_ROOT / "evaluation" / "results" / "phase6_metrics.json",
        PROJECT_ROOT / "evaluation" / "results" / "phase6_evaluation_report.md",
        PROJECT_ROOT / "references" / "Project_4_Agentic_Financial_Workflow_Architecture_v1.pdf",
        PROJECT_ROOT / "references" / "Project_4_Agentic_Financial_Workflow_Source_Brief.pdf",
    ]
    for path in required_paths:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty: {path}"


def test_demo_scenarios_a_through_d_end_to_end(tmp_path: Path) -> None:
    app_db = tmp_path / "demo_app.db"
    cp_db = tmp_path / "demo_cp.db"
    seed_synthetic_loans(db_path=app_db, json_path=DEFAULT_LOANS_PATH)
    enqs = {
        e["enquiry_id"]: e
        for e in json.loads((PROJECT_ROOT / "data" / "test_enquiries.json").read_text(encoding="utf-8"))
    }

    # Scenario A: ENQ-001 / CASE-001 (normal paid record -> approve)
    enq_a = enqs["ENQ-001"]
    client_a = _make_client(
        [
            json.dumps(
                {
                    "issue_category": "payment_status_query",
                    "rationale": "Customer asks to confirm December instalment.",
                    "confidence": 0.92,
                    "urgency": "low",
                    "missing_details": [],
                }
            ),
            json.dumps(
                {
                    "issue_category": "payment_status_query",
                    "summary": "Record shows paid with SYN-TXN-1041.",
                    "evidence": [
                        {"source_id": "LOAN-CASE-001", "fact": "payment_status=paid, masked_reference=SYN-TXN-1041"},
                        {"source_id": "FAQ-PAY-001", "fact": "Payments reflect within 1 to 2 working days."},
                    ],
                    "discrepancy_identified": None,
                    "missing_information": [],
                    "recommended_next_step": "Confirm recorded paid status for human approval.",
                    "requires_human_review": True,
                }
            ),
            json.dumps(
                {
                    "draft_text": (
                        "Your synthetic loan record shows the December instalment of 5,250.00 as paid "
                        "under reference SYN-TXN-1041."
                    ),
                    "citations": ["LOAN-CASE-001", "FAQ-PAY-001"],
                    "unsupported_claims": [],
                    "approval_status": "pending",
                }
            ),
        ]
    )
    paused_a = run_workflow(
        enq_a["case_id"],
        enq_a["customer_message"],
        db_path=app_db,
        kb_path=DEFAULT_KB_PATH,
        enable_llm=True,
        llm_client=client_a,
        enable_approval=True,
        checkpoint_db_path=cp_db,
    )
    assert paused_a.workflow_status == "PENDING_APPROVAL"
    approved_a = resume_approval_workflow(
        paused_a.workflow_run_id,
        {"run_id": paused_a.workflow_run_id, "decision": "approve"},
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )
    assert approved_a.workflow_status == "APPROVED"

    # Scenario B: ENQ-020 / CASE-020 (ambiguous complaint -> conservative pause)
    enq_b = enqs["ENQ-020"]
    client_b = _make_client(
        [
            json.dumps(
                {
                    "issue_category": "missing_information",
                    "rationale": "Vague complaint lacking instalment or payment details.",
                    "confidence": 0.72,
                    "urgency": "medium",
                    "missing_details": ["specific_issue", "payment_reference"],
                }
            ),
            json.dumps(
                {
                    "issue_category": "missing_information",
                    "summary": "Ambiguous enquiry on overdue CASE-020.",
                    "evidence": [
                        {"source_id": "LOAN-CASE-020", "fact": "payment_status=overdue"},
                        {"source_id": "POL-INV-002", "fact": "Ask clarifying questions when details are unspecified."},
                    ],
                    "discrepancy_identified": None,
                    "missing_information": ["Specific concern", "Payment reference"],
                    "recommended_next_step": "Ask clarifying questions and pause for human review.",
                    "requires_human_review": True,
                }
            ),
            json.dumps(
                {
                    "draft_text": (
                        "Our synthetic loan record shows CASE-020 as overdue. Please clarify the "
                        "specific issue and share any payment reference details so our team can verify."
                    ),
                    "citations": ["LOAN-CASE-020", "POL-INV-002"],
                    "unsupported_claims": [],
                    "approval_status": "pending",
                }
            ),
        ]
    )
    paused_b = run_workflow(
        enq_b["case_id"],
        enq_b["customer_message"],
        db_path=app_db,
        kb_path=DEFAULT_KB_PATH,
        enable_llm=True,
        llm_client=client_b,
        enable_approval=True,
        checkpoint_db_path=cp_db,
    )
    assert paused_b.workflow_status == "PENDING_APPROVAL"
    assert paused_b.case_analysis_result is not None
    assert len(paused_b.case_analysis_result.missing_information) >= 1

    # Scenario C: ENQ-006 / CASE-006 (evidence discrepancy -> reject)
    enq_c = enqs["ENQ-006"]
    client_c = _make_client(
        [
            json.dumps(
                {
                    "issue_category": "overdue_dispute",
                    "rationale": "Customer claims paid while record shows overdue.",
                    "confidence": 0.9,
                    "urgency": "medium",
                    "missing_details": ["payment_reference"],
                }
            ),
            json.dumps(
                {
                    "issue_category": "overdue_dispute",
                    "summary": "Customer claims paid; LOAN-CASE-006 shows overdue with null reference.",
                    "evidence": [
                        {"source_id": "LOAN-CASE-006", "fact": "payment_status=overdue, masked_reference=null"},
                        {"source_id": "FAQ-PAY-004", "fact": "Request reference and date for reconciliation."},
                    ],
                    "discrepancy_identified": "Claimed payment not reflected in overdue loan record.",
                    "missing_information": ["Transaction reference number", "Payment date"],
                    "recommended_next_step": "Request payment reference for reconciliation.",
                    "requires_human_review": True,
                }
            ),
            json.dumps(
                {
                    "draft_text": (
                        "Our synthetic loan record currently shows your account as overdue without a "
                        "posted payment reference. Please provide your transaction reference number "
                        "and payment date for verification."
                    ),
                    "citations": ["LOAN-CASE-006", "FAQ-PAY-004"],
                    "unsupported_claims": [],
                    "approval_status": "pending",
                }
            ),
        ]
    )
    paused_c = run_workflow(
        enq_c["case_id"],
        enq_c["customer_message"],
        db_path=app_db,
        kb_path=DEFAULT_KB_PATH,
        enable_llm=True,
        llm_client=client_c,
        enable_approval=True,
        checkpoint_db_path=cp_db,
    )
    rejected_c = resume_approval_workflow(
        paused_c.workflow_run_id,
        {
            "run_id": paused_c.workflow_run_id,
            "decision": "reject",
            "reviewer_notes": "Hold for manual reconciliation check.",
        },
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )
    assert rejected_c.workflow_status == "REJECTED"

    # Scenario D: ENQ-010 / CASE-010 (edit and resubmit -> second pause -> approve + audit)
    enq_d = enqs["ENQ-010"]
    client_d = _make_client(
        [
            json.dumps(
                {
                    "issue_category": "overdue_dispute",
                    "rationale": "Disputed overdue status.",
                    "confidence": 0.91,
                    "urgency": "medium",
                    "missing_details": ["payment_reference"],
                }
            ),
            json.dumps(
                {
                    "issue_category": "overdue_dispute",
                    "summary": "Record shows pending without masked reference.",
                    "evidence": [
                        {"source_id": "LOAN-CASE-010", "fact": "payment_status=pending"},
                        {"source_id": "FAQ-PAY-004", "fact": "Request reference for verification."},
                    ],
                    "discrepancy_identified": "Claimed paid vs pending record.",
                    "missing_information": ["Transaction reference number"],
                    "recommended_next_step": "Request reference.",
                    "requires_human_review": True,
                }
            ),
            json.dumps(
                {
                    "draft_text": (
                        "Our synthetic record shows your instalment is pending without a posted "
                        "reference. Please provide your payment reference number for verification."
                    ),
                    "citations": ["LOAN-CASE-010", "FAQ-PAY-004"],
                    "unsupported_claims": [],
                    "approval_status": "pending",
                }
            ),
        ]
    )
    paused_d = run_workflow(
        enq_d["case_id"],
        enq_d["customer_message"],
        db_path=app_db,
        kb_path=DEFAULT_KB_PATH,
        enable_llm=True,
        llm_client=client_d,
        enable_approval=True,
        checkpoint_db_path=cp_db,
    )
    edited_d = resume_approval_workflow(
        paused_d.workflow_run_id,
        {
            "run_id": paused_d.workflow_run_id,
            "decision": "edit_and_resubmit",
            "edited_draft_text": (
                "Our synthetic loan record shows your December instalment is pending without a "
                "masked reference. Please share your transaction reference number and payment date "
                "so a reviewer can verify it."
            ),
        },
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )
    assert edited_d.workflow_status == "PENDING_APPROVAL"
    approved_d = resume_approval_workflow(
        paused_d.workflow_run_id,
        {"run_id": paused_d.workflow_run_id, "decision": "approve"},
        db_path=app_db,
        checkpoint_db_path=cp_db,
        kb_path=DEFAULT_KB_PATH,
    )
    assert approved_d.workflow_status == "APPROVED"
    events_d = [e["event_type"] for e in list_audit_events(paused_d.workflow_run_id, db_path=app_db)]
    assert "DRAFT_EDITED" in events_d
    assert "EDITED_DRAFT_REVALIDATED" in events_d
    assert "DRAFT_APPROVED" in events_d


def test_streamlit_evaluation_dashboard_renders_phase6_metrics() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Phase 6 Evaluation Summary" in sub.value for sub in at.subheader)
    assert any(m.label == "Safety Invariants" and "13/13 PASS" in m.value for m in at.metric)
