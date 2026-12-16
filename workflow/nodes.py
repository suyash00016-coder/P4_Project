"""LangGraph node implementations for retrieval, local LLM intelligence, and human approval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from langgraph.types import interrupt
from pydantic import ValidationError

from database.db import (
    DEFAULT_DB_PATH,
    create_workflow_run,
    record_audit_event,
    update_workflow_run,
)
from llm.ollama_client import LLMServiceError, OllamaClient
from llm.prompts import (
    build_analysis_messages,
    build_classification_messages,
    build_drafting_messages,
)
from llm.structured_output import generate_structured_output
from retrieval.knowledge_retriever import DEFAULT_KB_PATH, retrieve_knowledge
from retrieval.loan_retriever import retrieve_loan, validate_case_identifier
from schemas.workflow_schemas import (
    ApprovalHistoryEntry,
    CaseAnalysisResult,
    ClassificationResult,
    CustomerEnquiryInput,
    HumanApprovalDecision,
    KnowledgeRetrievalResult,
    LoanRetrievalResult,
    ResponseDraft,
)
from workflow.financial_facts import build_verified_loan_facts
from workflow.quality_gate import evaluate_draft_quality
from workflow.state import Phase3WorkflowState, utc_now_iso

LoanRetrieverFn = Callable[..., LoanRetrievalResult]
KnowledgeRetrieverFn = Callable[..., KnowledgeRetrievalResult]


@dataclass(frozen=True)
class WorkflowNodeSet:
    """Container for independently testable Phase 3–5 LangGraph nodes."""

    validate_input: Callable[[Phase3WorkflowState], dict[str, Any]]
    retrieve_loan: Callable[[Phase3WorkflowState], dict[str, Any]]
    retrieve_knowledge: Callable[[Phase3WorkflowState], dict[str, Any]]
    finalize_workflow: Callable[[Phase3WorkflowState], dict[str, Any]]
    classify_issue: Callable[[Phase3WorkflowState], dict[str, Any]] | None = None
    analyse_case: Callable[[Phase3WorkflowState], dict[str, Any]] | None = None
    draft_response: Callable[[Phase3WorkflowState], dict[str, Any]] | None = None
    quality_gate: Callable[[Phase3WorkflowState], dict[str, Any]] | None = None
    human_approval: Callable[[Phase3WorkflowState], dict[str, Any]] | None = None


def _safe_audit(
    db_path: Path | str,
    run_id: str,
    node_or_state: str,
    event_type: str,
    source_ids: list[str] | None = None,
    decision: str | None = None,
    details: str | None = None,
) -> None:
    """Best-effort audit logging that never raises raw DB exceptions to callers."""
    try:
        record_audit_event(
            run_id=run_id,
            node_or_state=node_or_state,
            event_type=event_type,
            timestamp=utc_now_iso(),
            source_ids=source_ids,
            decision=decision,
            details=details,
            db_path=db_path,
        )
    except Exception:
        pass


def _safe_update_run(db_path: Path | str, **kwargs: Any) -> None:
    """Best-effort workflow_runs status update."""
    try:
        update_workflow_run(db_path=db_path, **kwargs)
    except Exception:
        pass


def validate_human_decision_payload(
    payload: HumanApprovalDecision | dict[str, Any],
    expected_run_id: str,
) -> HumanApprovalDecision:
    """Strictly validate a reviewer decision payload against run_id and Phase 5 rules."""
    decision = (
        payload
        if isinstance(payload, HumanApprovalDecision)
        else HumanApprovalDecision.model_validate(payload)
    )
    if decision.run_id != expected_run_id:
        raise ValueError(
            f"Cross-run approval rejected: decision run_id '{decision.run_id}' "
            f"does not match '{expected_run_id}'."
        )
    if decision.decision not in {"approve", "reject", "edit_and_resubmit"}:
        raise ValueError(f"Unsupported Phase 5 decision '{decision.decision}'.")
    if decision.decision == "reject" and not (
        decision.reviewer_notes and decision.reviewer_notes.strip()
    ):
        raise ValueError("Rejection reason (reviewer_notes) is required when rejecting a draft.")
    if decision.decision == "edit_and_resubmit" and not (
        decision.edited_draft_text and decision.edited_draft_text.strip()
    ):
        raise ValueError("Non-empty edited_draft_text is required for edit_and_resubmit.")
    return decision


def create_workflow_nodes(
    db_path: Path | str = DEFAULT_DB_PATH,
    kb_path: Path | str = DEFAULT_KB_PATH,
    loan_retriever_fn: LoanRetrieverFn = retrieve_loan,
    knowledge_retriever_fn: KnowledgeRetrieverFn = retrieve_knowledge,
    llm_client: OllamaClient | None = None,
    max_llm_retries: int = 1,
    enable_approval: bool = False,
) -> WorkflowNodeSet:
    """Build node callables bound to the configured SQLite DB, KB, and Ollama client."""

    def _get_llm_client() -> OllamaClient:
        return llm_client if llm_client is not None else OllamaClient()

    def _fail_llm_node(
        state: Phase3WorkflowState,
        nodes: list[str],
        node_name: str,
        exc: Exception,
    ) -> dict[str, Any]:
        msg = str(exc) if isinstance(exc, LLMServiceError) else (
            f"Unexpected failure in {node_name} ({type(exc).__name__})."
        )
        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state=node_name,
            event_type="LLM_NODE_FAILED",
            details=msg,
        )
        _safe_update_run(
            db_path=db_path,
            run_id=state.workflow_run_id,
            current_state="FAILED_LLM",
            error_message=msg,
            updated_at=utc_now_iso(),
        )
        return {
            "workflow_status": "FAILED_LLM",
            "error_message": msg,
            "executed_nodes": nodes,
        }

    def validate_input(state: Phase3WorkflowState) -> dict[str, Any]:
        nodes = [*state.executed_nodes, "validate_input"]
        try:
            create_workflow_run(
                run_id=state.workflow_run_id,
                case_id=state.case_id.strip() or "<EMPTY>",
                customer_message=state.enquiry_text,
                current_state="RUNNING",
                created_at=state.created_at,
                db_path=db_path,
            )
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="validate_input",
                event_type="WORKFLOW_STARTED",
                details=f"Started workflow for case_id={state.case_id.strip() or '<EMPTY>'}.",
            )
        except Exception as exc:
            err = f"Failed to initialize workflow persistence ({type(exc).__name__})."
            return {
                "validation_status": "invalid",
                "workflow_status": "FAILED_ERROR",
                "error_message": err,
                "executed_nodes": nodes,
            }

        try:
            validated = CustomerEnquiryInput(
                run_id=state.workflow_run_id,
                case_id=state.case_id,
                customer_message=state.enquiry_text,
                channel="local_demo",
                requested_language="en",
            )
            normalized_case_id = validate_case_identifier(validated.case_id)
        except ValidationError as exc:
            details = "; ".join(err.get("msg", "Invalid input") for err in exc.errors())
            msg = f"Input validation failed: {details}"
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="validate_input",
                event_type="INPUT_REJECTED",
                decision="reject",
                details=msg,
            )
            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                current_state="FAILED_VALIDATION",
                error_message=msg,
                updated_at=utc_now_iso(),
            )
            return {
                "validation_status": "invalid",
                "workflow_status": "FAILED_VALIDATION",
                "error_message": msg,
                "executed_nodes": nodes,
            }
        except ValueError as exc:
            msg = f"Input validation failed: {exc}"
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="validate_input",
                event_type="INPUT_REJECTED",
                decision="reject",
                details=msg,
            )
            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                current_state="FAILED_VALIDATION",
                error_message=msg,
                updated_at=utc_now_iso(),
            )
            return {
                "validation_status": "invalid",
                "workflow_status": "FAILED_VALIDATION",
                "error_message": msg,
                "executed_nodes": nodes,
            }
        except Exception as exc:
            msg = f"Unexpected error during input validation ({type(exc).__name__})."
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="validate_input",
                event_type="NODE_ERROR",
                details=msg,
            )
            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                current_state="FAILED_ERROR",
                error_message=msg,
                updated_at=utc_now_iso(),
            )
            return {
                "validation_status": "invalid",
                "workflow_status": "FAILED_ERROR",
                "error_message": msg,
                "executed_nodes": nodes,
            }

        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state="validate_input",
            event_type="INPUT_VALIDATED",
            decision="accept",
            details=f"Validated input for {normalized_case_id}.",
        )
        _safe_update_run(
            db_path=db_path,
            run_id=state.workflow_run_id,
            case_id=normalized_case_id,
            current_state="VALIDATED",
            updated_at=utc_now_iso(),
        )
        return {
            "case_id": normalized_case_id,
            "enquiry_text": validated.customer_message,
            "validation_status": "valid",
            "workflow_status": "RUNNING",
            "error_message": None,
            "executed_nodes": nodes,
        }

    def retrieve_loan_node(state: Phase3WorkflowState) -> dict[str, Any]:
        nodes = [*state.executed_nodes, "retrieve_loan"]
        try:
            result = loan_retriever_fn(state.case_id, db_path=db_path)
        except Exception as exc:
            msg = f"Loan retrieval failed safely ({type(exc).__name__})."
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="retrieve_loan",
                event_type="LOAN_RETRIEVAL_FAILED",
                details=msg,
            )
            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                current_state="FAILED_RETRIEVAL",
                error_message=msg,
                updated_at=utc_now_iso(),
            )
            return {
                "workflow_status": "FAILED_RETRIEVAL",
                "error_message": msg,
                "executed_nodes": nodes,
            }

        if not result.found or result.record is None:
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="retrieve_loan",
                event_type="LOAN_RETRIEVAL_FAILED",
                details=result.message,
            )
            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                current_state="FAILED_LOAN_NOT_FOUND",
                error_message=result.message,
                updated_at=utc_now_iso(),
            )
            return {
                "loan_retrieval_result": result,
                "workflow_status": "FAILED_LOAN_NOT_FOUND",
                "error_message": result.message,
                "executed_nodes": nodes,
            }

        verified_facts = build_verified_loan_facts(result.record)
        source_ids = [result.source_id] if result.source_id else []
        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state="retrieve_loan",
            event_type="LOAN_RETRIEVAL_COMPLETED",
            source_ids=source_ids,
            details=result.message,
        )
        _safe_update_run(
            db_path=db_path,
            run_id=state.workflow_run_id,
            current_state="LOAN_RETRIEVED",
            updated_at=utc_now_iso(),
        )
        return {
            "loan_retrieval_result": result,
            "verified_facts": verified_facts,
            "executed_nodes": nodes,
        }

    def retrieve_knowledge_node(state: Phase3WorkflowState) -> dict[str, Any]:
        nodes = [*state.executed_nodes, "retrieve_knowledge"]
        try:
            result = knowledge_retriever_fn(
                state.enquiry_text,
                top_k=3,
                kb_path=kb_path,
            )
        except Exception as exc:
            msg = f"Knowledge retrieval failed safely ({type(exc).__name__})."
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="retrieve_knowledge",
                event_type="KNOWLEDGE_RETRIEVAL_FAILED",
                details=msg,
            )
            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                current_state="FAILED_RETRIEVAL",
                error_message=msg,
                updated_at=utc_now_iso(),
            )
            return {
                "workflow_status": "FAILED_RETRIEVAL",
                "error_message": msg,
                "executed_nodes": nodes,
            }

        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state="retrieve_knowledge",
            event_type="KNOWLEDGE_RETRIEVAL_COMPLETED",
            source_ids=result.source_ids,
            details=result.message,
        )
        _safe_update_run(
            db_path=db_path,
            run_id=state.workflow_run_id,
            current_state="CONTEXT_RETRIEVED",
            updated_at=utc_now_iso(),
        )
        return {
            "knowledge_retrieval_result": result,
            "executed_nodes": nodes,
        }

    def classify_issue_node(state: Phase3WorkflowState) -> dict[str, Any]:
        nodes = [*state.executed_nodes, "classify_issue"]
        if (
            state.loan_retrieval_result is None
            or not state.loan_retrieval_result.found
            or state.loan_retrieval_result.record is None
        ):
            return {
                "workflow_status": "FAILED_LLM",
                "error_message": "Cannot classify issue without a verified synthetic loan record.",
                "executed_nodes": nodes,
            }

        try:
            client = _get_llm_client()
            messages = build_classification_messages(
                enquiry_text=state.enquiry_text,
                loan_record=state.loan_retrieval_result.record,
            )
            classification, attempts = generate_structured_output(
                client=client,
                messages=messages,
                response_model=ClassificationResult,
                max_retries=max_llm_retries,
            )
        except Exception as exc:
            return _fail_llm_node(state, nodes, "classify_issue", exc)

        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state="classify_issue",
            event_type="ISSUE_CLASSIFIED",
            decision=classification.issue_category.value,
            details=(
                f"model={client.config.model} confidence={classification.confidence:.2f} "
                f"attempts={attempts}"
            ),
        )
        _safe_update_run(
            db_path=db_path,
            run_id=state.workflow_run_id,
            model_version=client.config.model,
            current_state="CLASSIFIED",
            updated_at=utc_now_iso(),
        )
        return {
            "classification_result": classification,
            "model_name": client.config.model,
            "executed_nodes": nodes,
        }

    def analyse_case_node(state: Phase3WorkflowState) -> dict[str, Any]:
        nodes = [*state.executed_nodes, "analyse_case"]
        if (
            state.loan_retrieval_result is None
            or state.loan_retrieval_result.record is None
            or state.knowledge_retrieval_result is None
            or state.classification_result is None
        ):
            return {
                "workflow_status": "FAILED_LLM",
                "error_message": "Cannot analyse case without retrieval and classification prerequisites.",
                "executed_nodes": nodes,
            }

        try:
            client = _get_llm_client()
            messages = build_analysis_messages(
                enquiry_text=state.enquiry_text,
                loan_record=state.loan_retrieval_result.record,
                knowledge_result=state.knowledge_retrieval_result,
                classification=state.classification_result,
                verified_facts=state.verified_facts,
            )
            analysis, attempts = generate_structured_output(
                client=client,
                messages=messages,
                response_model=CaseAnalysisResult,
                max_retries=max_llm_retries,
            )
        except Exception as exc:
            return _fail_llm_node(state, nodes, "analyse_case", exc)

        ev_sources = [item.source_id for item in analysis.evidence]
        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state="analyse_case",
            event_type="CASE_ANALYSED",
            source_ids=ev_sources,
            details=(
                f"model={client.config.model} requires_human_review={analysis.requires_human_review} "
                f"attempts={attempts}"
            ),
        )
        _safe_update_run(
            db_path=db_path,
            run_id=state.workflow_run_id,
            current_state="ANALYSED",
            updated_at=utc_now_iso(),
        )
        return {
            "case_analysis_result": analysis,
            "executed_nodes": nodes,
        }

    def draft_response_node(state: Phase3WorkflowState) -> dict[str, Any]:
        nodes = [*state.executed_nodes, "draft_response"]
        if (
            state.loan_retrieval_result is None
            or state.loan_retrieval_result.record is None
            or state.knowledge_retrieval_result is None
            or state.classification_result is None
            or state.case_analysis_result is None
        ):
            return {
                "workflow_status": "FAILED_LLM",
                "error_message": "Cannot draft response without retrieval, classification, and analysis.",
                "executed_nodes": nodes,
            }

        try:
            client = _get_llm_client()
            messages = build_drafting_messages(
                enquiry_text=state.enquiry_text,
                loan_record=state.loan_retrieval_result.record,
                knowledge_result=state.knowledge_retrieval_result,
                classification=state.classification_result,
                analysis=state.case_analysis_result,
                verified_facts=state.verified_facts,
            )
            draft, attempts = generate_structured_output(
                client=client,
                messages=messages,
                response_model=ResponseDraft,
                max_retries=max_llm_retries,
            )
            # Enforce pending approval status deterministically; never trust LLM approval fields.
            draft = draft.model_copy(update={"approval_status": "pending"})
        except Exception as exc:
            return _fail_llm_node(state, nodes, "draft_response", exc)

        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state="draft_response",
            event_type="RESPONSE_DRAFTED",
            source_ids=draft.citations,
            decision="pending",
            details=f"model={client.config.model} attempts={attempts}",
        )
        _safe_update_run(
            db_path=db_path,
            run_id=state.workflow_run_id,
            original_draft_text=draft.draft_text,
            current_state="DRAFTED",
            updated_at=utc_now_iso(),
        )
        return {
            "response_draft": draft,
            "original_draft_text": draft.draft_text,
            "executed_nodes": nodes,
        }

    def quality_gate_node(state: Phase3WorkflowState) -> dict[str, Any]:
        nodes = [*state.executed_nodes, "quality_gate"]
        gate = evaluate_draft_quality(
            loan_result=state.loan_retrieval_result,
            knowledge_result=state.knowledge_retrieval_result,
            classification=state.classification_result,
            analysis=state.case_analysis_result,
            draft=state.response_draft,
            verified_facts=state.verified_facts,
        )

        orig_text = state.original_draft_text or (
            state.response_draft.draft_text if state.response_draft else None
        )
        is_edit_revalidation = state.approval_attempt > 1 and state.edited_draft_text is not None

        if enable_approval and is_edit_revalidation:
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="quality_gate",
                event_type="EDITED_DRAFT_REVALIDATED",
                source_ids=gate.validated_source_ids,
                decision="pass" if gate.passed else "fail",
                details="; ".join(gate.failure_reasons) if gate.failure_reasons else "Edited draft passed quality gate.",
            )

        if gate.passed:
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="quality_gate",
                event_type="QUALITY_GATE_PASSED",
                source_ids=gate.validated_source_ids,
                decision="pass",
                details=(
                    f"warnings={len(gate.warnings)}"
                    + (f" ({'; '.join(gate.warnings)})" if gate.warnings else "")
                ),
            )
            if enable_approval:
                next_attempt = 1 if state.approval_attempt == 0 else state.approval_attempt
                if state.approval_attempt == 0:
                    _safe_audit(
                        db_path=db_path,
                        run_id=state.workflow_run_id,
                        node_or_state="quality_gate",
                        event_type="APPROVAL_REQUESTED",
                        source_ids=gate.validated_source_ids,
                        decision="pending_approval",
                        details=f"Human approval requested (attempt={next_attempt}).",
                    )
                _safe_audit(
                    db_path=db_path,
                    run_id=state.workflow_run_id,
                    node_or_state="quality_gate",
                    event_type="APPROVAL_PAUSED",
                    source_ids=gate.validated_source_ids,
                    decision="pending_approval",
                    details=f"Paused at human_approval interrupt (attempt={next_attempt}).",
                )
                _safe_update_run(
                    db_path=db_path,
                    run_id=state.workflow_run_id,
                    current_state="PENDING_APPROVAL",
                    approval_status="pending_approval",
                    original_draft_text=orig_text,
                    edited_draft_text=state.edited_draft_text,
                    quality_gate_result_json=gate.model_dump_json(),
                    updated_at=utc_now_iso(),
                )
                return {
                    "quality_gate_result": gate,
                    "original_draft_text": orig_text,
                    "approval_status": "pending_approval",
                    "pending_approval": True,
                    "approval_attempt": next_attempt,
                    "executed_nodes": nodes,
                }

            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                current_state="QUALITY_CHECK",
                quality_gate_result_json=gate.model_dump_json(),
                updated_at=utc_now_iso(),
            )
            return {
                "quality_gate_result": gate,
                "original_draft_text": orig_text,
                "executed_nodes": nodes,
            }

        reason_text = "; ".join(gate.failure_reasons)
        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state="quality_gate",
            event_type="QUALITY_GATE_FAILED",
            source_ids=gate.validated_source_ids,
            decision="fail",
            details=reason_text,
        )
        _safe_update_run(
            db_path=db_path,
            run_id=state.workflow_run_id,
            current_state="FAILED_QUALITY_GATE",
            approval_status="blocked_quality_gate" if enable_approval else None,
            original_draft_text=orig_text,
            edited_draft_text=state.edited_draft_text,
            quality_gate_result_json=gate.model_dump_json(),
            error_message=reason_text,
            updated_at=utc_now_iso(),
        )
        return {
            "quality_gate_result": gate,
            "original_draft_text": orig_text,
            "approval_status": "blocked_quality_gate" if enable_approval else state.approval_status,
            "pending_approval": False,
            "approved_draft_text": None,
            "workflow_status": "FAILED_QUALITY_GATE",
            "error_message": f"Quality gate failed: {reason_text}",
            "executed_nodes": nodes,
        }

    def human_approval_node(state: Phase3WorkflowState) -> dict[str, Any]:
        nodes = [*state.executed_nodes, "human_approval"]
        if (
            state.quality_gate_result is None
            or not state.quality_gate_result.passed
            or state.response_draft is None
        ):
            msg = "Approval blocked: draft did not pass the deterministic quality gate."
            return {
                "approval_status": "blocked_quality_gate",
                "pending_approval": False,
                "approved_draft_text": None,
                "workflow_status": "FAILED_QUALITY_GATE",
                "error_message": msg,
                "executed_nodes": nodes,
            }

        # Pause graph execution until explicitly resumed via Command(resume=...).
        # No DB writes happen before interrupt() so resuming never duplicates audit rows.
        resume_payload = interrupt(
            {
                "workflow_run_id": state.workflow_run_id,
                "case_id": state.case_id,
                "approval_attempt": max(1, state.approval_attempt),
                "draft_text": state.response_draft.draft_text,
                "citations": list(state.response_draft.citations),
            }
        )

        try:
            decision = validate_human_decision_payload(
                resume_payload,
                expected_run_id=state.workflow_run_id,
            )
        except (ValidationError, ValueError) as exc:
            msg = f"Invalid human approval decision rejected: {exc}"
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="human_approval",
                event_type="APPROVAL_DECISION_REJECTED",
                decision="reject",
                details=msg,
            )
            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                current_state="FAILED_ERROR",
                error_message=msg,
                updated_at=utc_now_iso(),
            )
            return {
                "approval_status": "blocked_quality_gate",
                "pending_approval": False,
                "approved_draft_text": None,
                "workflow_status": "FAILED_ERROR",
                "error_message": msg,
                "executed_nodes": nodes,
            }

        ts = utc_now_iso()
        attempt = max(1, state.approval_attempt)

        if decision.decision == "approve":
            approved_text = state.response_draft.draft_text
            entry = ApprovalHistoryEntry(
                attempt=attempt,
                decision="approve",
                reviewer_id=decision.reviewer_id,
                reviewer_comments=decision.reviewer_notes,
                draft_text_snapshot=approved_text,
                quality_gate_passed=True,
                timestamp=ts,
            )
            new_history = [*state.approval_history, entry]
            history_json = json.dumps([h.model_dump(mode="json") for h in new_history])
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="human_approval",
                event_type="DRAFT_APPROVED",
                source_ids=list(state.response_draft.citations),
                decision="approve",
                details=f"reviewer={decision.reviewer_id} attempt={attempt}",
            )
            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                current_state="APPROVED",
                approval_status="approved",
                approval_decision="approve",
                reviewer_id=decision.reviewer_id,
                reviewer_comments=decision.reviewer_notes,
                approved_draft_text=approved_text,
                approval_timestamp=ts,
                approval_history_json=history_json,
                updated_at=ts,
            )
            return {
                "approval_status": "approved",
                "approval_decision": decision,
                "reviewer_id": decision.reviewer_id,
                "reviewer_comments": decision.reviewer_notes,
                "approved_draft_text": approved_text,
                "approval_timestamp": ts,
                "pending_approval": False,
                "approval_history": new_history,
                "response_draft": state.response_draft.model_copy(
                    update={"approval_status": "approved"}
                ),
                "executed_nodes": nodes,
            }

        if decision.decision == "reject":
            entry = ApprovalHistoryEntry(
                attempt=attempt,
                decision="reject",
                reviewer_id=decision.reviewer_id,
                reviewer_comments=decision.reviewer_notes,
                draft_text_snapshot=state.response_draft.draft_text,
                quality_gate_passed=True,
                timestamp=ts,
            )
            new_history = [*state.approval_history, entry]
            history_json = json.dumps([h.model_dump(mode="json") for h in new_history])
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="human_approval",
                event_type="DRAFT_REJECTED",
                source_ids=list(state.response_draft.citations),
                decision="reject",
                details=f"reviewer={decision.reviewer_id} reason={decision.reviewer_notes}",
            )
            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                current_state="REJECTED",
                approval_status="rejected",
                approval_decision="reject",
                reviewer_id=decision.reviewer_id,
                reviewer_comments=decision.reviewer_notes,
                approval_timestamp=ts,
                approval_history_json=history_json,
                error_message=f"Draft rejected by reviewer: {decision.reviewer_notes}",
                updated_at=ts,
            )
            return {
                "approval_status": "rejected",
                "approval_decision": decision,
                "reviewer_id": decision.reviewer_id,
                "reviewer_comments": decision.reviewer_notes,
                "approved_draft_text": None,
                "approval_timestamp": ts,
                "pending_approval": False,
                "approval_history": new_history,
                "workflow_status": "REJECTED",
                "error_message": f"Draft rejected by reviewer: {decision.reviewer_notes}",
                "response_draft": state.response_draft.model_copy(
                    update={"approval_status": "rejected"}
                ),
                "executed_nodes": nodes,
            }

        # edit_and_resubmit: preserve original_draft_text, invalidate previous approval,
        # update draft_text, and route back to quality_gate.
        edited_text = (decision.edited_draft_text or "").strip()
        entry = ApprovalHistoryEntry(
            attempt=attempt,
            decision="edit_and_resubmit",
            reviewer_id=decision.reviewer_id,
            reviewer_comments=decision.reviewer_notes,
            draft_text_snapshot=edited_text,
            quality_gate_passed=None,
            timestamp=ts,
        )
        new_history = [*state.approval_history, entry]
        history_json = json.dumps([h.model_dump(mode="json") for h in new_history])
        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state="human_approval",
            event_type="DRAFT_EDITED",
            source_ids=list(state.response_draft.citations),
            decision="edit_and_resubmit",
            details=f"reviewer={decision.reviewer_id} attempt={attempt}",
        )
        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state="human_approval",
            event_type="APPROVAL_RESUBMITTED",
            source_ids=list(state.response_draft.citations),
            decision="pending_approval",
            details=f"Edited draft submitted for quality gate revalidation (attempt={attempt + 1}).",
        )
        _safe_update_run(
            db_path=db_path,
            run_id=state.workflow_run_id,
            current_state="QUALITY_CHECK",
            approval_status="pending_approval",
            approval_decision="edit_and_resubmit",
            reviewer_id=decision.reviewer_id,
            reviewer_comments=decision.reviewer_notes,
            edited_draft_text=edited_text,
            approval_history_json=history_json,
            updated_at=ts,
        )
        return {
            "approval_status": "pending_approval",
            "approval_decision": None,
            "reviewer_id": decision.reviewer_id,
            "reviewer_comments": decision.reviewer_notes,
            "edited_draft_text": edited_text,
            "approved_draft_text": None,
            "approval_timestamp": None,
            "pending_approval": False,
            "approval_attempt": attempt + 1,
            "approval_history": new_history,
            "response_draft": state.response_draft.model_copy(
                update={"draft_text": edited_text, "approval_status": "pending"}
            ),
            "executed_nodes": nodes,
        }

    def finalize_workflow(state: Phase3WorkflowState) -> dict[str, Any]:
        nodes = [*state.executed_nodes, "finalize_workflow"]
        completed_at = utc_now_iso()

        loan_src = (
            [state.loan_retrieval_result.source_id]
            if state.loan_retrieval_result and state.loan_retrieval_result.source_id
            else []
        )
        kb_srcs = (
            list(state.knowledge_retrieval_result.source_ids)
            if state.knowledge_retrieval_result
            else []
        )
        all_sources = [*loan_src, *kb_srcs]

        if enable_approval and state.response_draft is not None:
            if state.workflow_status == "RUNNING":
                # Deterministic anti-bypass verification: cannot reach APPROVED without
                # a valid HumanApprovalDecision(decision='approve') + passed quality gate.
                valid_approval = (
                    state.approval_status == "approved"
                    and state.approval_decision is not None
                    and state.approval_decision.decision == "approve"
                    and state.approval_decision.run_id == state.workflow_run_id
                    and bool(state.approved_draft_text)
                    and state.quality_gate_result is not None
                    and state.quality_gate_result.passed
                    and any(h.decision == "approve" for h in state.approval_history)
                )
                if not valid_approval:
                    bypass_msg = "Approval bypass blocked: missing verified human approval decision."
                    _safe_audit(
                        db_path=db_path,
                        run_id=state.workflow_run_id,
                        node_or_state="finalize_workflow",
                        event_type="APPROVAL_BYPASS_BLOCKED",
                        source_ids=all_sources,
                        decision="blocked",
                        details=bypass_msg,
                    )
                    _safe_update_run(
                        db_path=db_path,
                        run_id=state.workflow_run_id,
                        current_state="FAILED_ERROR",
                        approval_status="blocked_quality_gate",
                        error_message=bypass_msg,
                        workflow_summary=bypass_msg,
                        updated_at=completed_at,
                        completed_at=completed_at,
                    )
                    return {
                        "approval_status": "blocked_quality_gate",
                        "approved_draft_text": None,
                        "pending_approval": False,
                        "workflow_status": "FAILED_ERROR",
                        "error_message": bypass_msg,
                        "workflow_summary": bypass_msg,
                        "completed_at": completed_at,
                        "executed_nodes": nodes,
                    }

                final_status = "APPROVED"
                summary = (
                    f"Workflow APPROVED for {state.case_id} by reviewer '{state.reviewer_id}' "
                    f"after {state.approval_attempt} review attempt(s). Citations: "
                    f"{', '.join(state.quality_gate_result.validated_source_ids)}. "
                    "Draft remains simulated only; no external notification or financial action executed."
                )
                _safe_audit(
                    db_path=db_path,
                    run_id=state.workflow_run_id,
                    node_or_state="finalize_workflow",
                    event_type="WORKFLOW_FINALIZED",
                    source_ids=all_sources,
                    decision="APPROVED",
                    details=summary,
                )
                _safe_audit(
                    db_path=db_path,
                    run_id=state.workflow_run_id,
                    node_or_state="finalize_workflow",
                    event_type="WORKFLOW_COMPLETED",
                    source_ids=all_sources,
                    decision="APPROVED",
                    details=summary,
                )
                _safe_update_run(
                    db_path=db_path,
                    run_id=state.workflow_run_id,
                    model_version=state.model_name,
                    current_state="APPROVED",
                    approval_status="approved",
                    error_message=None,
                    workflow_summary=summary,
                    updated_at=completed_at,
                    completed_at=completed_at,
                )
                return {
                    "workflow_status": final_status,
                    "workflow_summary": summary,
                    "completed_at": completed_at,
                    "executed_nodes": nodes,
                }

            final_status = state.workflow_status
            reason = state.error_message or "Workflow terminated during human review or quality check."
            summary = (
                f"Workflow finalized with status {final_status}: {reason} "
                f"Executed nodes: {' -> '.join(nodes)}."
            )
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="finalize_workflow",
                event_type="WORKFLOW_FINALIZED",
                source_ids=all_sources,
                decision=final_status,
                details=summary,
            )
            _safe_audit(
                db_path=db_path,
                run_id=state.workflow_run_id,
                node_or_state="finalize_workflow",
                event_type="WORKFLOW_TERMINATED",
                source_ids=all_sources,
                decision=final_status,
                details=summary,
            )
            _safe_update_run(
                db_path=db_path,
                run_id=state.workflow_run_id,
                model_version=state.model_name,
                current_state=final_status,
                error_message=state.error_message,
                workflow_summary=summary,
                updated_at=completed_at,
                completed_at=completed_at,
            )
            return {
                "workflow_status": final_status,
                "workflow_summary": summary,
                "completed_at": completed_at,
                "executed_nodes": nodes,
            }

        # Phase 3 / Phase 4 (non-interrupt) finalization path
        if state.workflow_status == "RUNNING":
            final_status = "COMPLETED"
            kb_count = len(kb_srcs)
            kb_note = (
                f"retrieved {kb_count} FAQ/policy document(s) ({', '.join(kb_srcs)})"
                if kb_count > 0
                else "found 0 matching FAQ/policy documents"
            )
            if state.response_draft is not None and state.quality_gate_result is not None:
                cat = (
                    state.classification_result.issue_category.value
                    if state.classification_result
                    else "unknown"
                )
                summary = (
                    f"Completed Phase 4 workflow for {state.case_id} using local model "
                    f"'{state.model_name}': validated input, retrieved synthetic loan "
                    f"({', '.join(loan_src)}), {kb_note}, classified as '{cat}', "
                    "analysed evidence, drafted grounded response, and passed deterministic "
                    "quality gate. AI-generated draft - Human approval required before use "
                    "(Phase 5 human approval interrupt is not yet implemented)."
                )
            else:
                summary = (
                    f"Completed deterministic Phase 3 pipeline for {state.case_id}: "
                    f"validated input, retrieved synthetic loan ({', '.join(loan_src)}), and {kb_note}. "
                    "Not yet implemented: AI issue classification, AI case analysis, response drafting, "
                    "quality gate, and human approval (Phases 4-5)."
                )
            event_type = "WORKFLOW_COMPLETED"
        else:
            final_status = state.workflow_status
            reason = state.error_message or "Workflow terminated due to validation, retrieval, or LLM failure."
            summary = (
                f"Workflow terminated with status {final_status}: {reason} "
                f"Executed nodes: {' -> '.join(nodes)}."
            )
            event_type = "WORKFLOW_TERMINATED"

        _safe_audit(
            db_path=db_path,
            run_id=state.workflow_run_id,
            node_or_state="finalize_workflow",
            event_type=event_type,
            source_ids=all_sources,
            decision=final_status,
            details=summary,
        )
        _safe_update_run(
            db_path=db_path,
            run_id=state.workflow_run_id,
            model_version=state.model_name,
            current_state=final_status,
            error_message=state.error_message,
            workflow_summary=summary,
            updated_at=completed_at,
            completed_at=completed_at,
        )

        return {
            "workflow_status": final_status,
            "workflow_summary": summary,
            "completed_at": completed_at,
            "executed_nodes": nodes,
        }

    return WorkflowNodeSet(
        validate_input=validate_input,
        retrieve_loan=retrieve_loan_node,
        retrieve_knowledge=retrieve_knowledge_node,
        finalize_workflow=finalize_workflow,
        classify_issue=classify_issue_node,
        analyse_case=analyse_case_node,
        draft_response=draft_response_node,
        quality_gate=quality_gate_node,
        human_approval=human_approval_node,
    )
