"""LangGraph StateGraph construction, checkpointing, interrupt, and resume helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from database.db import DEFAULT_DB_PATH, get_workflow_run, list_workflow_runs
from llm.ollama_client import OllamaClient, OllamaConfig
from retrieval.knowledge_retriever import DEFAULT_KB_PATH, retrieve_knowledge
from retrieval.loan_retriever import retrieve_loan
from schemas.workflow_schemas import HumanApprovalDecision
from workflow.nodes import (
    KnowledgeRetrieverFn,
    LoanRetrieverFn,
    WorkflowNodeSet,
    create_workflow_nodes,
    validate_human_decision_payload,
)
from workflow.state import Phase3WorkflowState, utc_now_iso

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_DB_PATH = PROJECT_ROOT / "data" / "p4_checkpoints.db"


def route_after_validation(state: Phase3WorkflowState) -> str:
    """Proceed to loan retrieval only when input validation succeeded."""
    if state.validation_status == "valid" and state.workflow_status == "RUNNING":
        return "retrieve_loan"
    return "finalize_workflow"


def route_after_loan_retrieval(state: Phase3WorkflowState) -> str:
    """Proceed to knowledge retrieval only when a matching synthetic loan was found."""
    if (
        state.workflow_status == "RUNNING"
        and state.loan_retrieval_result is not None
        and state.loan_retrieval_result.found
    ):
        return "retrieve_knowledge"
    return "finalize_workflow"


def route_after_knowledge_retrieval(state: Phase3WorkflowState) -> str:
    """Always proceed to finalize_workflow in Phase 3 mode."""
    return "finalize_workflow"


def route_after_knowledge_to_llm(state: Phase3WorkflowState) -> str:
    """Proceed to LLM issue classification only when knowledge retrieval succeeded."""
    if state.workflow_status == "RUNNING" and state.knowledge_retrieval_result is not None:
        return "classify_issue"
    return "finalize_workflow"


def route_after_classification(state: Phase3WorkflowState) -> str:
    """Proceed to case analysis only when classification succeeded."""
    if state.workflow_status == "RUNNING" and state.classification_result is not None:
        return "analyse_case"
    return "finalize_workflow"


def route_after_analysis(state: Phase3WorkflowState) -> str:
    """Proceed to response drafting only when case analysis succeeded."""
    if state.workflow_status == "RUNNING" and state.case_analysis_result is not None:
        return "draft_response"
    return "finalize_workflow"


def route_after_drafting(state: Phase3WorkflowState) -> str:
    """Proceed to deterministic quality gate only when drafting succeeded."""
    if state.workflow_status == "RUNNING" and state.response_draft is not None:
        return "quality_gate"
    return "finalize_workflow"


def route_after_quality_gate(state: Phase3WorkflowState) -> str:
    """Always finalize after quality gate when Phase 5 approval is disabled."""
    return "finalize_workflow"


def route_after_quality_gate_to_approval(state: Phase3WorkflowState) -> str:
    """Route to human_approval only if quality gate passed; otherwise finalize."""
    if (
        state.workflow_status == "RUNNING"
        and state.quality_gate_result is not None
        and state.quality_gate_result.passed
    ):
        return "human_approval"
    return "finalize_workflow"


def route_after_human_approval(state: Phase3WorkflowState) -> str:
    """Re-run quality_gate on edited drafts; otherwise finalize approval or rejection."""
    if (
        state.approval_status == "pending_approval"
        and state.approval_decision is None
        and state.edited_draft_text is not None
        and state.workflow_status == "RUNNING"
    ):
        return "quality_gate"
    return "finalize_workflow"


def build_workflow_graph(
    db_path: Path | str = DEFAULT_DB_PATH,
    kb_path: Path | str = DEFAULT_KB_PATH,
    loan_retriever_fn: LoanRetrieverFn = retrieve_loan,
    knowledge_retriever_fn: KnowledgeRetrieverFn = retrieve_knowledge,
    node_set: WorkflowNodeSet | None = None,
    enable_llm: bool = False,
    llm_client: OllamaClient | None = None,
    max_llm_retries: int = 1,
    enable_approval: bool = False,
    checkpointer: Any | None = None,
) -> Any:
    """Compile the Phase 3, Phase 4, or Phase 5 checkpointed LangGraph workflow."""
    use_approval = enable_approval
    use_llm = enable_llm or llm_client is not None or use_approval
    nodes = node_set or create_workflow_nodes(
        db_path=db_path,
        kb_path=kb_path,
        loan_retriever_fn=loan_retriever_fn,
        knowledge_retriever_fn=knowledge_retriever_fn,
        llm_client=llm_client,
        max_llm_retries=max_llm_retries,
        enable_approval=use_approval,
    )

    builder = StateGraph(Phase3WorkflowState)
    builder.add_node("validate_input", nodes.validate_input)
    builder.add_node("retrieve_loan", nodes.retrieve_loan)
    builder.add_node("retrieve_knowledge", nodes.retrieve_knowledge)
    builder.add_node("finalize_workflow", nodes.finalize_workflow)

    builder.add_edge(START, "validate_input")
    builder.add_conditional_edges(
        "validate_input",
        route_after_validation,
        {
            "retrieve_loan": "retrieve_loan",
            "finalize_workflow": "finalize_workflow",
        },
    )
    builder.add_conditional_edges(
        "retrieve_loan",
        route_after_loan_retrieval,
        {
            "retrieve_knowledge": "retrieve_knowledge",
            "finalize_workflow": "finalize_workflow",
        },
    )

    if use_llm:
        assert nodes.classify_issue is not None
        assert nodes.analyse_case is not None
        assert nodes.draft_response is not None
        assert nodes.quality_gate is not None

        builder.add_node("classify_issue", nodes.classify_issue)
        builder.add_node("analyse_case", nodes.analyse_case)
        builder.add_node("draft_response", nodes.draft_response)
        builder.add_node("quality_gate", nodes.quality_gate)

        builder.add_conditional_edges(
            "retrieve_knowledge",
            route_after_knowledge_to_llm,
            {
                "classify_issue": "classify_issue",
                "finalize_workflow": "finalize_workflow",
            },
        )
        builder.add_conditional_edges(
            "classify_issue",
            route_after_classification,
            {
                "analyse_case": "analyse_case",
                "finalize_workflow": "finalize_workflow",
            },
        )
        builder.add_conditional_edges(
            "analyse_case",
            route_after_analysis,
            {
                "draft_response": "draft_response",
                "finalize_workflow": "finalize_workflow",
            },
        )
        builder.add_conditional_edges(
            "draft_response",
            route_after_drafting,
            {
                "quality_gate": "quality_gate",
                "finalize_workflow": "finalize_workflow",
            },
        )
        if use_approval:
            assert nodes.human_approval is not None
            builder.add_node("human_approval", nodes.human_approval)
            builder.add_conditional_edges(
                "quality_gate",
                route_after_quality_gate_to_approval,
                {
                    "human_approval": "human_approval",
                    "finalize_workflow": "finalize_workflow",
                },
            )
            builder.add_conditional_edges(
                "human_approval",
                route_after_human_approval,
                {
                    "quality_gate": "quality_gate",
                    "finalize_workflow": "finalize_workflow",
                },
            )
        else:
            builder.add_conditional_edges(
                "quality_gate",
                route_after_quality_gate,
                {"finalize_workflow": "finalize_workflow"},
            )
    else:
        builder.add_conditional_edges(
            "retrieve_knowledge",
            route_after_knowledge_retrieval,
            {"finalize_workflow": "finalize_workflow"},
        )

    builder.add_edge("finalize_workflow", END)
    return builder.compile(checkpointer=checkpointer)


def _normalize_graph_result(raw_result: dict[str, Any]) -> Phase3WorkflowState:
    """Convert raw LangGraph invoke output into validated Phase3WorkflowState."""
    interrupted = "__interrupt__" in raw_result
    cleaned = {k: v for k, v in raw_result.items() if k != "__interrupt__"}
    state = Phase3WorkflowState.model_validate(cleaned)
    if interrupted:
        state = state.model_copy(
            update={
                "workflow_status": "PENDING_APPROVAL",
                "approval_status": "pending_approval",
                "pending_approval": True,
                "workflow_summary": (
                    f"Workflow paused for mandatory human approval (run_id: {state.workflow_run_id}, "
                    f"attempt: {max(1, state.approval_attempt)}). Review and choose Approve, "
                    "Reject, or Edit and resubmit."
                ),
            }
        )
    return state


def run_workflow(
    case_id: str,
    enquiry_text: str,
    *,
    workflow_run_id: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
    kb_path: Path | str = DEFAULT_KB_PATH,
    loan_retriever_fn: LoanRetrieverFn = retrieve_loan,
    knowledge_retriever_fn: KnowledgeRetrieverFn = retrieve_knowledge,
    node_set: WorkflowNodeSet | None = None,
    enable_llm: bool = False,
    llm_client: OllamaClient | None = None,
    max_llm_retries: int = 1,
    enable_approval: bool = False,
    checkpoint_db_path: Path | str = DEFAULT_CHECKPOINT_DB_PATH,
) -> Phase3WorkflowState:
    """Execute the LangGraph workflow (Phase 3, Phase 4, or Phase 5 interrupt)."""
    use_approval = enable_approval
    use_llm = enable_llm or llm_client is not None or use_approval
    prefix = "run_p5_" if use_approval else ("run_p4_" if use_llm else "run_p3_")
    run_id = workflow_run_id or f"{prefix}{uuid4().hex[:12]}"
    created_at = utc_now_iso()

    resolved_model_name: str | None = None
    if use_llm:
        if llm_client is not None:
            resolved_model_name = llm_client.config.model
        else:
            try:
                resolved_model_name = OllamaConfig.from_env().model
            except ValueError:
                resolved_model_name = None

    initial_state = Phase3WorkflowState(
        workflow_run_id=run_id,
        case_id=case_id if isinstance(case_id, str) else "",
        enquiry_text=enquiry_text if isinstance(enquiry_text, str) else "",
        model_name=resolved_model_name,
        created_at=created_at,
    )

    try:
        if use_approval:
            cp_path = Path(checkpoint_db_path)
            cp_path.parent.mkdir(parents=True, exist_ok=True)
            with SqliteSaver.from_conn_string(str(cp_path)) as checkpointer:
                graph = build_workflow_graph(
                    db_path=db_path,
                    kb_path=kb_path,
                    loan_retriever_fn=loan_retriever_fn,
                    knowledge_retriever_fn=knowledge_retriever_fn,
                    node_set=node_set,
                    enable_llm=True,
                    llm_client=llm_client,
                    max_llm_retries=max_llm_retries,
                    enable_approval=True,
                    checkpointer=checkpointer,
                )
                raw_result = graph.invoke(
                    initial_state,
                    config={"configurable": {"thread_id": run_id}},
                )
                return _normalize_graph_result(raw_result)

        graph = build_workflow_graph(
            db_path=db_path,
            kb_path=kb_path,
            loan_retriever_fn=loan_retriever_fn,
            knowledge_retriever_fn=knowledge_retriever_fn,
            node_set=node_set,
            enable_llm=use_llm,
            llm_client=llm_client,
            max_llm_retries=max_llm_retries,
            enable_approval=False,
        )
        raw_result = graph.invoke(initial_state)
        return _normalize_graph_result(raw_result)
    except Exception as exc:
        return Phase3WorkflowState(
            workflow_run_id=run_id,
            case_id=initial_state.case_id,
            enquiry_text=initial_state.enquiry_text,
            validation_status="invalid",
            model_name=resolved_model_name,
            workflow_status="FAILED_ERROR",
            error_message=f"Workflow execution stopped safely ({type(exc).__name__}).",
            workflow_summary="Workflow encountered an unexpected runtime error and terminated safely.",
            created_at=created_at,
            completed_at=utc_now_iso(),
        )


def resume_approval_workflow(
    workflow_run_id: str,
    decision_payload: HumanApprovalDecision | dict[str, Any],
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    checkpoint_db_path: Path | str = DEFAULT_CHECKPOINT_DB_PATH,
    kb_path: Path | str = DEFAULT_KB_PATH,
    llm_client: OllamaClient | None = None,
) -> Phase3WorkflowState:
    """Resume a paused Phase 5 workflow run from SQLite checkpoint with an explicit decision."""
    if not workflow_run_id or not workflow_run_id.strip():
        raise ValueError("workflow_run_id is required to resume approval.")

    run_row = get_workflow_run(workflow_run_id, db_path=db_path)
    if run_row is None:
        raise ValueError(f"Unknown workflow_run_id '{workflow_run_id}'.")
    if run_row["current_state"] != "PENDING_APPROVAL":
        raise ValueError(
            f"Workflow run '{workflow_run_id}' is not pending approval "
            f"(current_state={run_row['current_state']})."
        )

    validated_decision = validate_human_decision_payload(
        decision_payload,
        expected_run_id=workflow_run_id,
    )

    cp_path = Path(checkpoint_db_path)
    if not cp_path.exists():
        raise ValueError(f"Checkpoint database not found: {cp_path}")

    with SqliteSaver.from_conn_string(str(cp_path)) as checkpointer:
        graph = build_workflow_graph(
            db_path=db_path,
            kb_path=kb_path,
            enable_llm=True,
            llm_client=llm_client,
            enable_approval=True,
            checkpointer=checkpointer,
        )
        config = {"configurable": {"thread_id": workflow_run_id}}
        snapshot = graph.get_state(config)
        if not snapshot.next or "human_approval" not in snapshot.next:
            raise ValueError(
                f"Workflow run '{workflow_run_id}' has no active human_approval interrupt."
            )

        current_state = Phase3WorkflowState.model_validate(snapshot.values)
        if (
            current_state.quality_gate_result is None
            or not current_state.quality_gate_result.passed
        ):
            raise ValueError(
                "Approval blocked: checkpointed draft did not pass the quality gate."
            )

        raw_result = graph.invoke(
            Command(resume=validated_decision.model_dump(mode="json")),
            config=config,
        )
        return _normalize_graph_result(raw_result)


def get_pending_workflow_state(
    workflow_run_id: str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    checkpoint_db_path: Path | str = DEFAULT_CHECKPOINT_DB_PATH,
    kb_path: Path | str = DEFAULT_KB_PATH,
) -> Phase3WorkflowState | None:
    """Inspect a paused workflow's checkpointed state without resuming it."""
    run_row = get_workflow_run(workflow_run_id, db_path=db_path)
    if run_row is None or run_row["current_state"] != "PENDING_APPROVAL":
        return None

    cp_path = Path(checkpoint_db_path)
    if not cp_path.exists():
        return None

    with SqliteSaver.from_conn_string(str(cp_path)) as checkpointer:
        graph = build_workflow_graph(
            db_path=db_path,
            kb_path=kb_path,
            enable_llm=True,
            enable_approval=True,
            checkpointer=checkpointer,
        )
        snapshot = graph.get_state({"configurable": {"thread_id": workflow_run_id}})
        if not snapshot.values or "human_approval" not in snapshot.next:
            return None
        state = Phase3WorkflowState.model_validate(snapshot.values)
        return state.model_copy(
            update={
                "workflow_status": "PENDING_APPROVAL",
                "approval_status": "pending_approval",
                "pending_approval": True,
            }
        )


def list_pending_workflow_runs(db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return workflow runs currently waiting in PENDING_APPROVAL state."""
    return list_workflow_runs(current_state="PENDING_APPROVAL", db_path=db_path)
