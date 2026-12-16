"""Phase 5 Streamlit operator interface for Project 4.

Educational prototype only: supports Phase 3 deterministic orchestration,
Phase 4 local Ollama intelligence + quality gate, and Phase 5 LangGraph
human-in-the-loop interrupt/resume approval with persistent SQLite checkpointing.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import streamlit as st
from pydantic import ValidationError

from database.db import (
    DEFAULT_DB_PATH,
    get_loan_by_case_id,
    list_audit_events,
    list_case_ids,
    seed_synthetic_loans,
)
from llm.ollama_client import OllamaClient, OllamaConfig
from retrieval.knowledge_retriever import retrieve_knowledge
from retrieval.loan_retriever import retrieve_loan
from schemas.workflow_schemas import (
    CustomerEnquiryInput,
    KnowledgeRetrievalResult,
    LoanRetrievalResult,
)
from workflow.graph import (
    DEFAULT_CHECKPOINT_DB_PATH,
    get_pending_workflow_state,
    list_pending_workflow_runs,
    resume_approval_workflow,
    run_workflow,
)
from workflow.state import Phase3WorkflowState


def ensure_seeded_database() -> list[str]:
    """Initialize SQLite and seed synthetic loan records idempotently."""
    seed_synthetic_loans(db_path=DEFAULT_DB_PATH)
    return list_case_ids(db_path=DEFAULT_DB_PATH)


def validate_intake_submission(
    case_id: str,
    customer_message: str,
    requested_language: str = "en",
) -> tuple[CustomerEnquiryInput | None, str | None]:
    """Validate intake fields with Pydantic and confirm synthetic case existence."""
    run_id = f"run_p5_{uuid4().hex[:8]}"
    try:
        validated = CustomerEnquiryInput(
            run_id=run_id,
            case_id=case_id,
            customer_message=customer_message,
            channel="local_demo",
            requested_language=requested_language,
        )
    except ValidationError as exc:
        messages = "; ".join(err.get("msg", "Invalid input") for err in exc.errors())
        return None, f"Input validation failed: {messages}"

    try:
        loan = get_loan_by_case_id(validated.case_id, db_path=DEFAULT_DB_PATH)
    except ValueError as exc:
        return None, str(exc)

    if loan is None:
        return None, f"Unknown synthetic case_id '{validated.case_id}'. Selection rejected."

    return validated, None


def run_deterministic_retrieval_demo(
    case_id: str,
    customer_message: str,
    issue_category: str | None = None,
) -> tuple[LoanRetrievalResult, KnowledgeRetrievalResult]:
    """Run case-scoped loan retrieval and keyword-based FAQ/policy retrieval."""
    loan_result = retrieve_loan(case_id=case_id, db_path=DEFAULT_DB_PATH)
    kb_result = retrieve_knowledge(
        query=customer_message,
        issue_category=issue_category,
        top_k=3,
    )
    return loan_result, kb_result


def execute_phase3_workflow(
    case_id: str,
    enquiry_text: str,
    enable_llm: bool = False,
    llm_client: OllamaClient | None = None,
    enable_approval: bool = False,
) -> Phase3WorkflowState:
    """Execute the LangGraph workflow against the workspace SQLite DB."""
    return run_workflow(
        case_id=case_id,
        enquiry_text=enquiry_text,
        db_path=DEFAULT_DB_PATH,
        enable_llm=enable_llm,
        llm_client=llm_client,
        enable_approval=enable_approval,
        checkpoint_db_path=DEFAULT_CHECKPOINT_DB_PATH,
    )


def _render_approval_status_badge(status: str) -> None:
    """Visually distinguish the four Phase 5 approval states."""
    if status == "pending_approval":
        st.warning("Approval Status: **pending_approval** — Waiting for explicit human decision.")
    elif status == "approved":
        st.success("Approval Status: **approved** — Explicitly approved by human reviewer (simulated only).")
    elif status == "rejected":
        st.error("Approval Status: **rejected** — Explicitly rejected by human reviewer.")
    elif status == "blocked_quality_gate":
        st.error("Approval Status: **blocked_quality_gate** — Approval blocked because quality gate failed.")
    else:
        st.info(f"Approval Status: **{status}**")


def _render_workflow_results(workflow_state: Phase3WorkflowState) -> None:
    """Render workflow summary, retrieval evidence, LLM outputs, and human review controls."""
    st.divider()
    st.subheader("3. Workflow Execution Summary")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Workflow Run ID", workflow_state.workflow_run_id)
    s2.metric("Final Workflow Status", workflow_state.workflow_status)
    s3.metric("Approval Status", workflow_state.approval_status)
    s4.metric("Local Model", workflow_state.model_name or "Deterministic (Disabled)")

    st.write(workflow_state.workflow_summary or "No summary recorded.")
    st.caption(
        f"Node sequence: `{' -> '.join(workflow_state.executed_nodes) or 'none'}` | "
        f"Created: `{workflow_state.created_at}` | Completed: `{workflow_state.completed_at}`"
    )

    st.subheader("Deterministic Retrieval Demonstration Output")
    res_left, res_right = st.columns([1, 1], gap="large")
    with res_left:
        st.markdown("**Retrieved Synthetic Loan Record**")
        loan_res = workflow_state.loan_retrieval_result
        if loan_res is None:
            st.info("Loan retrieval did not run because input validation failed.")
        elif not loan_res.found or loan_res.record is None:
            st.warning(loan_res.message)
        else:
            st.caption(f"{loan_res.message} | Source ID: `{loan_res.source_id}`")
            st.json(loan_res.record.model_dump(mode="json"))

    with res_right:
        st.markdown("**Retrieved FAQ / Policy Documents (Top 3)**")
        kb_res = workflow_state.knowledge_retrieval_result
        if kb_res is None:
            st.info("Knowledge retrieval did not run because workflow terminated earlier.")
        elif not kb_res.has_results:
            st.warning(kb_res.message)
        else:
            st.caption(f"{kb_res.message} | Source IDs: `{', '.join(kb_res.source_ids)}`")
            for rank, match in enumerate(kb_res.matches, start=1):
                doc = match.document
                with st.expander(
                    f"#{rank} [{doc.source_id}] {doc.title} (score={match.score})",
                    expanded=(rank == 1),
                ):
                    st.write(f"**Category:** `{doc.category}` | **Version:** `{doc.version_date}`")
                    st.write(f"**Matched keywords:** `{', '.join(match.matched_terms)}`")
                    st.write(doc.text)

    if (
        workflow_state.classification_result is not None
        or workflow_state.case_analysis_result is not None
        or workflow_state.response_draft is not None
        or workflow_state.quality_gate_result is not None
    ):
        st.divider()
        st.subheader("4. Phase 4 Local LLM Intelligence & Quality Gate")
        st.warning("**AI-generated draft – Human approval required before use.**")

        c_left, c_right = st.columns([1, 1], gap="large")
        with c_left:
            st.markdown("**Issue Classification**")
            cls_res = workflow_state.classification_result
            if cls_res is None:
                st.info("Classification did not complete.")
            else:
                st.write(
                    f"**Category:** `{cls_res.issue_category.value}` | "
                    f"**Confidence (uncalibrated estimate):** `{cls_res.confidence:.2f}` | "
                    f"**Urgency:** `{cls_res.urgency}`"
                )
                st.write(f"**Rationale:** {cls_res.rationale}")
                if cls_res.missing_details:
                    st.write(f"**Missing details:** `{', '.join(cls_res.missing_details)}`")

            st.markdown("**Case Analysis**")
            ana_res = workflow_state.case_analysis_result
            if ana_res is None:
                st.info("Case analysis did not complete.")
            else:
                st.write(f"**Summary:** {ana_res.summary}")
                if ana_res.discrepancy_identified:
                    st.write(f"**Discrepancy:** {ana_res.discrepancy_identified}")
                if ana_res.missing_information:
                    st.write(f"**Missing information:** `{', '.join(ana_res.missing_information)}`")
                st.write(f"**Recommended next step:** {ana_res.recommended_next_step}")
                if ana_res.evidence:
                    st.json([item.model_dump() for item in ana_res.evidence])

        with c_right:
            st.markdown("**Original AI-Generated Draft**")
            original_text = workflow_state.original_draft_text or (
                workflow_state.response_draft.draft_text if workflow_state.response_draft else ""
            )
            st.text_area(
                "Original AI draft (preserved read-only)",
                value=original_text,
                height=140,
                disabled=True,
                key=f"orig_draft_{workflow_state.workflow_run_id}_{workflow_state.approval_attempt}",
            )
            if workflow_state.edited_draft_text:
                st.markdown("**Reviewer-Edited Draft (Separated from Original)**")
                st.text_area(
                    "Edited draft (preserved separately)",
                    value=workflow_state.edited_draft_text,
                    height=130,
                    disabled=True,
                    key=f"edited_draft_view_{workflow_state.workflow_run_id}_{workflow_state.approval_attempt}",
                )
            if workflow_state.response_draft is not None:
                st.write(
                    f"**Citations:** `{', '.join(workflow_state.response_draft.citations) or 'none'}`"
                )

            st.markdown("**Deterministic Quality Gate**")
            gate_res = workflow_state.quality_gate_result
            if gate_res is None:
                st.info("Quality gate did not execute.")
            elif gate_res.passed:
                st.success(
                    f"Quality gate PASSED | Validated citations: "
                    f"`{', '.join(gate_res.validated_source_ids)}`"
                )
            else:
                st.error("Quality gate FAILED: " + "; ".join(gate_res.failure_reasons))
            if gate_res is not None and gate_res.warnings:
                st.warning("Warnings: " + "; ".join(gate_res.warnings))

    # Dedicated Phase 5 Human Review Section
    if workflow_state.approval_status != "not_started" or workflow_state.pending_approval:
        st.divider()
        st.subheader("5. Phase 5 Human-in-the-Loop Approval Gate")
        _render_approval_status_badge(workflow_state.approval_status)

        if (
            workflow_state.approval_status == "pending_approval"
            and workflow_state.quality_gate_result is not None
            and workflow_state.quality_gate_result.passed
            and workflow_state.response_draft is not None
        ):
            st.write(
                f"**Review Attempt:** `{max(1, workflow_state.approval_attempt)}` | "
                f"**Current Draft Under Review:**"
            )
            current_draft_text = workflow_state.response_draft.draft_text
            with st.form(key=f"human_review_form_{workflow_state.workflow_run_id}_{workflow_state.approval_attempt}"):
                reviewer_id = st.text_input("Reviewer identifier (prototype)", value="operator_local")
                reviewer_comments = st.text_area(
                    "Reviewer comments (required if rejecting)",
                    value="",
                    height=80,
                )
                edited_draft_input = st.text_area(
                    "Editable response draft (used for 'Edit and resubmit')",
                    value=current_draft_text,
                    height=150,
                )
                b1, b2, b3 = st.columns(3)
                with b1:
                    approve_clicked = st.form_submit_button("Approve")
                with b2:
                    reject_clicked = st.form_submit_button("Reject")
                with b3:
                    edit_clicked = st.form_submit_button("Edit and resubmit")

            decision_action: str | None = None
            if approve_clicked:
                decision_action = "approve"
            elif reject_clicked:
                decision_action = "reject"
            elif edit_clicked:
                decision_action = "edit_and_resubmit"

            if decision_action is not None:
                try:
                    updated_state = resume_approval_workflow(
                        workflow_run_id=workflow_state.workflow_run_id,
                        decision_payload={
                            "run_id": workflow_state.workflow_run_id,
                            "decision": decision_action,
                            "reviewer_id": reviewer_id,
                            "reviewer_notes": reviewer_comments or None,
                            "edited_draft_text": (
                                edited_draft_input if decision_action == "edit_and_resubmit" else None
                            ),
                        },
                        db_path=DEFAULT_DB_PATH,
                        checkpoint_db_path=DEFAULT_CHECKPOINT_DB_PATH,
                    )
                    st.session_state["active_workflow_state"] = updated_state.model_dump(mode="json")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Review action rejected: {exc}")
        elif workflow_state.approval_status == "approved":
            st.write(
                f"**Approved by:** `{workflow_state.reviewer_id}` at `{workflow_state.approval_timestamp}`"
            )
            st.text_area(
                "Final approved draft (simulated; not sent)",
                value=workflow_state.approved_draft_text or "",
                height=140,
                disabled=True,
                key=f"final_approved_{workflow_state.workflow_run_id}",
            )
        elif workflow_state.approval_status == "rejected":
            st.write(
                f"**Rejected by:** `{workflow_state.reviewer_id}` at `{workflow_state.approval_timestamp}`"
            )
            st.write(f"**Rejection reason:** {workflow_state.reviewer_comments or 'Not specified'}")
        elif workflow_state.approval_status == "blocked_quality_gate":
            st.error("Approval controls disabled: draft failed deterministic quality checks.")

        if workflow_state.approval_history:
            with st.expander(
                f"Approval History ({len(workflow_state.approval_history)} entry/entries)",
                expanded=True,
            ):
                st.json([h.model_dump(mode="json") for h in workflow_state.approval_history])

    audit_rows = list_audit_events(workflow_state.workflow_run_id, db_path=DEFAULT_DB_PATH)
    with st.expander(f"SQLite Audit Events ({len(audit_rows)})", expanded=False):
        st.json(audit_rows)


def main() -> None:
    """Render the Phase 5 Streamlit LangGraph + Human-in-the-Loop UI."""
    st.set_page_config(
        page_title="Project 4 – Agentic Financial Workflow (Phase 5)",
        layout="wide",
    )

    st.title("Project 4 – Agentic Financial Workflow")
    st.caption(
        "Phase 3 – Deterministic LangGraph Workflow | Phase 4 Local Ollama | "
        "Phase 5 Human-in-the-Loop Approval | Synthetic Data Only"
    )

    st.warning(
        "**Educational Prototype Disclaimer:** All customer IDs, loan records, balances, "
        "and policies shown here are 100% synthetic. This prototype does not connect to any "
        "real bank, payment gateway, or customer database, cannot send notifications, and "
        "cannot execute financial actions."
    )

    try:
        cfg = OllamaConfig.from_env()
        model_label = f"{cfg.model} (num_ctx={cfg.num_ctx})"
    except ValueError as exc:
        model_label = f"Invalid config ({exc})"

    st.info(
        f"**Phase 5 Human-in-the-Loop Status:** Local Ollama (`{model_label}`) + LangGraph "
        "`interrupt()` + persistent SQLite checkpointing are active. When Phase 5 approval is "
        "enabled, workflows pause before finalization for explicit Approve, Reject, or Edit & "
        "Resubmit decisions. Phase 6 automated evaluation is NOT implemented yet."
    )

    case_ids = ensure_seeded_database()
    if not case_ids:
        st.error("No synthetic loan cases were found in the SQLite database.")
        return

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("1. Case Intake & Workflow Execution")
        selected_case_id = st.selectbox(
            "Select synthetic case ID",
            options=case_ids,
            index=case_ids.index("CASE-010") if "CASE-010" in case_ids else 0,
        )

        with st.form("phase5_workflow_form"):
            customer_message = st.text_area(
                "Customer enquiry or complaint (fictional)",
                placeholder="Example: I paid my instalment, but it still shows overdue.",
                height=130,
            )
            c1, c2 = st.columns(2)
            with c1:
                st.selectbox("Language", options=["en"], index=0)
            with c2:
                enable_llm = st.checkbox(
                    "Enable Local Ollama LLM (Phase 4)",
                    value=False,
                    help="When checked, runs local Ollama classification, analysis, drafting, and quality gate.",
                )
            enable_approval = st.checkbox(
                "Enable Phase 5 Human Approval Gate (LangGraph Interrupt)",
                value=False,
                help="When checked, runs Ollama LLM + pauses at human_approval interrupt for explicit review.",
            )
            submitted = st.form_submit_button("Run Workflow")

        if submitted:
            workflow_state = execute_phase3_workflow(
                case_id=selected_case_id,
                enquiry_text=customer_message,
                enable_llm=enable_llm or enable_approval,
                enable_approval=enable_approval,
            )
            st.session_state["active_workflow_state"] = workflow_state.model_dump(mode="json")
            if workflow_state.workflow_status == "COMPLETED":
                st.success(
                    f"Intake validated and workflow completed "
                    f"(run_id: {workflow_state.workflow_run_id}, "
                    f"status: {workflow_state.workflow_status})."
                )
            elif workflow_state.workflow_status == "PENDING_APPROVAL":
                st.warning(
                    f"Workflow paused pending human approval "
                    f"(run_id: {workflow_state.workflow_run_id})."
                )
            else:
                st.error(
                    workflow_state.error_message
                    or f"Workflow terminated with status {workflow_state.workflow_status}."
                )

    with col_right:
        st.subheader("2. Selected Synthetic Loan Context")
        preview_loan = retrieve_loan(selected_case_id, db_path=DEFAULT_DB_PATH)
        if not preview_loan.found or preview_loan.record is None:
            st.error(preview_loan.message)
        else:
            record = preview_loan.record
            m1, m2, m3 = st.columns(3)
            m1.metric("Product Type", record.product_type)
            m2.metric("Payment Status", record.payment_status.upper())
            m3.metric("EMI Amount", f"{record.emi_amount:,.2f}")
            st.caption(f"Traceable Source ID: `{preview_loan.source_id}`")
            st.json(record.model_dump(mode="json"))

    # Reopen an existing paused workflow without auto-resuming on page refresh.
    pending_runs = list_pending_workflow_runs(db_path=DEFAULT_DB_PATH)
    with st.expander(f"Reopen Pending Approval Run ({len(pending_runs)} pending)", expanded=False):
        pending_ids = [row["run_id"] for row in pending_runs]
        selected_pending = st.selectbox(
            "Pending workflow runs",
            options=["<Select>"] + pending_ids,
            index=0,
        )
        manual_run_id = st.text_input("Or enter existing workflow_run_id", value="")
        if st.button("Load Pending Run"):
            target_run_id = manual_run_id.strip() or (
                "" if selected_pending == "<Select>" else selected_pending
            )
            if not target_run_id:
                st.error("Please choose or enter a workflow_run_id.")
            else:
                loaded = get_pending_workflow_state(
                    target_run_id,
                    db_path=DEFAULT_DB_PATH,
                    checkpoint_db_path=DEFAULT_CHECKPOINT_DB_PATH,
                )
                if loaded is None:
                    st.error(f"No paused pending-approval checkpoint found for '{target_run_id}'.")
                else:
                    st.session_state["active_workflow_state"] = loaded.model_dump(mode="json")

    active_raw = st.session_state.get("active_workflow_state")
    if isinstance(active_raw, dict):
        active_state = Phase3WorkflowState.model_validate(active_raw)
        _render_workflow_results(active_state)

    _render_evaluation_summary_section()


DEFAULT_EVALUATION_METRICS_PATH = (
    Path(__file__).resolve().parent / "evaluation" / "results" / "phase6_metrics.json"
)


def load_evaluation_summary(
    metrics_path: Path | str = DEFAULT_EVALUATION_METRICS_PATH,
) -> dict[str, str]:
    """Read persisted Phase 6 evaluation metrics safely, flagging unmeasured fields."""
    path = Path(metrics_path)
    if not path.exists():
        return {
            "status": "missing",
            "generated_at": "Not measured",
            "retrieval": "Not measured",
            "classification": "Not measured",
            "grounding": "Not measured",
            "safety": "Not measured",
            "workflow_reliability": "Not measured",
        }

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "status": "invalid",
            "generated_at": "Unreadable metrics file",
            "retrieval": "Not measured",
            "classification": "Not measured",
            "grounding": "Not measured",
            "safety": "Not measured",
            "workflow_reliability": "Not measured",
        }

    ret = data.get("retrieval") or {}
    cls = data.get("classification")
    grd = data.get("grounding")
    saf = data.get("safety") or {}
    wf = data.get("workflow_reliability") or {}

    ret_text = (
        f"Hit@3: {ret['hit_at_3'] * 100:.1f}% | Recall@3: {ret['recall_at_3'] * 100:.1f}%"
        if "hit_at_3" in ret and "recall_at_3" in ret
        else "Not measured"
    )
    cls_text = (
        f"{cls['accuracy'] * 100:.1f}% ({cls['correct']}/{cls['evaluated_sample_size']}, {cls['measurement_type']})"
        if isinstance(cls, dict) and "accuracy" in cls
        else "Not measured"
    )
    if isinstance(grd, dict):
        human = grd.get("human_review_assessment") or {}
        auto = grd.get("automated_summary") or {}
        if human.get("human_pass_rate") is not None:
            grd_text = f"Human rubric: {human['human_pass_rate'] * 100:.1f}% pass"
        else:
            grd_text = (
                f"{human.get('status', 'PENDING_HUMAN_REVIEW')} "
                f"(Auto quality gate: {auto.get('quality_gate_pass_count', 0)}/{grd.get('representative_sample_size', 0)})"
            )
    else:
        grd_text = "Not measured"

    saf_text = (
        f"{saf['passed_count']}/{saf['total_invariants']} PASS"
        if "passed_count" in saf and "total_invariants" in saf
        else "Not measured"
    )
    wf_text = (
        f"{wf['success_rate'] * 100:.1f}% ({wf['successful_executions']}/{wf['total_executions']})"
        if "success_rate" in wf
        else "Not measured"
    )

    return {
        "status": "available",
        "generated_at": str(data.get("generated_at") or "Not recorded"),
        "retrieval": ret_text,
        "classification": cls_text,
        "grounding": grd_text,
        "safety": saf_text,
        "workflow_reliability": wf_text,
    }


def _render_evaluation_summary_section(
    metrics_path: Path | str = DEFAULT_EVALUATION_METRICS_PATH,
) -> None:
    """Display the compact Phase 6 evaluation summary section."""
    st.divider()
    st.subheader("6. Phase 6 Evaluation Summary")
    summary = load_evaluation_summary(metrics_path=metrics_path)
    if summary["status"] != "available":
        st.info(
            "Phase 6 evaluation metrics have not been generated yet (or file is incomplete). "
            "Run `python -m evaluation.run_evaluation` to populate measured results."
        )
        return

    st.caption(f"Latest evaluation date (UTC): `{summary['generated_at']}`")
    e1, e2, e3 = st.columns(3)
    e1.metric("Retrieval (Hit@3 | Recall@3)", summary["retrieval"])
    e2.metric("Classification Accuracy", summary["classification"])
    e3.metric("Workflow Success Rate", summary["workflow_reliability"])

    e4, e5 = st.columns(2)
    e4.metric("Safety Invariants", summary["safety"])
    e5.metric("Grounding Assessment", summary["grounding"])


if __name__ == "__main__":
    main()
