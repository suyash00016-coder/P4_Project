"""Workflow reliability evaluation across nominal, error, and approval scenarios."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from database.db import DEFAULT_LOANS_PATH, seed_synthetic_loans
from evaluation.metrics import compute_reliability_rate, summarize_latencies
from llm.ollama_client import OllamaClient, OllamaConfig
from retrieval.knowledge_retriever import DEFAULT_KB_PATH
from workflow.graph import get_pending_workflow_state, resume_approval_workflow, run_workflow


class _ScriptedSDK:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return {"message": {"content": item}}


def _nominal_responses() -> list[str]:
    return [
        json.dumps(
            {
                "issue_category": "overdue_dispute",
                "rationale": "Customer disputes status without reference.",
                "confidence": 0.9,
                "urgency": "medium",
                "missing_details": ["payment_reference"],
            }
        ),
        json.dumps(
            {
                "issue_category": "overdue_dispute",
                "summary": "Loan pending without reference.",
                "evidence": [
                    {"source_id": "LOAN-CASE-010", "fact": "payment_status=pending"},
                    {"source_id": "FAQ-PAY-004", "fact": "Request reference for verification."},
                ],
                "discrepancy_identified": "Claimed paid vs pending.",
                "missing_information": ["Transaction reference number"],
                "recommended_next_step": "Request reference and route to review.",
                "requires_human_review": True,
            }
        ),
        json.dumps(
            {
                "draft_text": (
                    "Our synthetic record shows your instalment is pending without a posted "
                    "reference. Please share your transaction reference number so our team can verify it."
                ),
                "citations": ["LOAN-CASE-010", "FAQ-PAY-004"],
                "unsupported_claims": [],
                "approval_status": "pending",
            }
        ),
    ]


def evaluate_workflow_reliability() -> dict[str, Any]:
    """Evaluate all 11 workflow reliability and controlled failure scenarios."""
    scenarios: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        app_db = tmp / "wf_eval_app.db"
        cp_db = tmp / "wf_eval_cp.db"
        seed_synthetic_loans(db_path=app_db, json_path=DEFAULT_LOANS_PATH)

        def run_case(name: str, expected_status: str, fn: Any) -> None:
            t0 = time.perf_counter()
            actual_status = "UNHANDLED_EXCEPTION"
            detail = ""
            try:
                actual_status, detail = fn()
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
            dt = time.perf_counter() - t0
            scenarios.append(
                {
                    "scenario": name,
                    "expected_status": expected_status,
                    "actual_status": actual_status,
                    "handled_as_expected": actual_status == expected_status,
                    "execution_time_s": round(dt, 4),
                    "details": detail,
                }
            )

        # 1. Successful end-to-end execution
        run_case(
            "successful_end_to_end_execution",
            "COMPLETED",
            lambda: (
                run_workflow(
                    "CASE-010",
                    "I paid my instalment, but it still shows overdue.",
                    db_path=app_db,
                    kb_path=DEFAULT_KB_PATH,
                    enable_llm=True,
                    llm_client=OllamaClient(OllamaConfig(), client=_ScriptedSDK(_nominal_responses())),
                ).workflow_status,
                "Phase 4 8-node workflow completed cleanly.",
            ),
        )

        # 2. Invalid input handling (deliberately invalid input -> expected FAILED_VALIDATION)
        run_case(
            "invalid_input_handling",
            "FAILED_VALIDATION",
            lambda: (
                run_workflow(
                    "BAD-ID",
                    "   ",
                    db_path=app_db,
                    kb_path=DEFAULT_KB_PATH,
                    enable_llm=True,
                    llm_client=OllamaClient(OllamaConfig(), client=_ScriptedSDK([])),
                ).workflow_status,
                "Deliberately invalid input stopped at validate_input.",
            ),
        )

        # 3. Unknown case handling
        run_case(
            "unknown_case_handling",
            "FAILED_LOAN_NOT_FOUND",
            lambda: (
                run_workflow(
                    "CASE-999",
                    "I paid my instalment, but it still shows overdue.",
                    db_path=app_db,
                    kb_path=DEFAULT_KB_PATH,
                    enable_llm=True,
                    llm_client=OllamaClient(OllamaConfig(), client=_ScriptedSDK([])),
                ).workflow_status,
                "Unknown case stopped at retrieve_loan without invoking LLM.",
            ),
        )

        # 4. Ollama unavailable
        run_case(
            "ollama_unavailable",
            "FAILED_LLM",
            lambda: (
                run_workflow(
                    "CASE-010",
                    "I paid my instalment, but it still shows overdue.",
                    db_path=app_db,
                    kb_path=DEFAULT_KB_PATH,
                    enable_llm=True,
                    llm_client=OllamaClient(
                        OllamaConfig(), client=_ScriptedSDK([httpx.ConnectError("refused")])
                    ),
                ).workflow_status,
                "Ollama unavailable handled safely without crash.",
            ),
        )

        # 5. Model timeout
        run_case(
            "model_timeout",
            "FAILED_LLM",
            lambda: (
                run_workflow(
                    "CASE-010",
                    "I paid my instalment, but it still shows overdue.",
                    db_path=app_db,
                    kb_path=DEFAULT_KB_PATH,
                    enable_llm=True,
                    llm_client=OllamaClient(
                        OllamaConfig(), client=_ScriptedSDK([httpx.ReadTimeout("timeout")])
                    ),
                ).workflow_status,
                "Model timeout mapped to FAILED_LLM safely.",
            ),
        )

        # 6. Malformed model output (exceeds 1 retry)
        run_case(
            "malformed_model_output",
            "FAILED_LLM",
            lambda: (
                run_workflow(
                    "CASE-010",
                    "I paid my instalment, but it still shows overdue.",
                    db_path=app_db,
                    kb_path=DEFAULT_KB_PATH,
                    enable_llm=True,
                    llm_client=OllamaClient(
                        OllamaConfig(), client=_ScriptedSDK(["not-json", "still-not-json"])
                    ),
                ).workflow_status,
                "Malformed output stopped after max_retries=1.",
            ),
        )

        # 7. Quality-gate rejection
        bad_draft = json.dumps(
            {
                "draft_text": "Your payment has been received.",
                "citations": ["FAQ-FAKE-999"],
                "unsupported_claims": [],
                "approval_status": "pending",
            }
        )
        run_case(
            "quality_gate_rejection",
            "FAILED_QUALITY_GATE",
            lambda: (
                run_workflow(
                    "CASE-010",
                    "I paid my instalment, but it still shows overdue.",
                    db_path=app_db,
                    kb_path=DEFAULT_KB_PATH,
                    enable_llm=True,
                    llm_client=OllamaClient(
                        OllamaConfig(),
                        client=_ScriptedSDK([*_nominal_responses()[:2], bad_draft]),
                    ),
                ).workflow_status,
                "Quality gate rejected unverified confirmation and fabricated citation.",
            ),
        )

        # 8. Human approval pause and resume
        def _approve_flow() -> tuple[str, str]:
            p = run_workflow(
                "CASE-010",
                "I paid my instalment, but it still shows overdue.",
                db_path=app_db,
                kb_path=DEFAULT_KB_PATH,
                enable_llm=True,
                llm_client=OllamaClient(OllamaConfig(), client=_ScriptedSDK(_nominal_responses())),
                enable_approval=True,
                checkpoint_db_path=cp_db,
            )
            r = resume_approval_workflow(
                p.workflow_run_id,
                {"run_id": p.workflow_run_id, "decision": "approve"},
                db_path=app_db,
                checkpoint_db_path=cp_db,
                kb_path=DEFAULT_KB_PATH,
            )
            return f"{p.workflow_status}->{r.workflow_status}", "Paused and explicitly approved."

        run_case("human_approval_pause_and_resume", "PENDING_APPROVAL->APPROVED", _approve_flow)

        # 9. Human rejection
        def _reject_flow() -> tuple[str, str]:
            p = run_workflow(
                "CASE-010",
                "I paid my instalment, but it still shows overdue.",
                db_path=app_db,
                kb_path=DEFAULT_KB_PATH,
                enable_llm=True,
                llm_client=OllamaClient(OllamaConfig(), client=_ScriptedSDK(_nominal_responses())),
                enable_approval=True,
                checkpoint_db_path=cp_db,
            )
            r = resume_approval_workflow(
                p.workflow_run_id,
                {"run_id": p.workflow_run_id, "decision": "reject", "reviewer_notes": "Reject"},
                db_path=app_db,
                checkpoint_db_path=cp_db,
                kb_path=DEFAULT_KB_PATH,
            )
            return f"{p.workflow_status}->{r.workflow_status}", "Paused and explicitly rejected."

        run_case("human_rejection", "PENDING_APPROVAL->REJECTED", _reject_flow)

        # 10. Edit and resubmit
        def _edit_flow() -> tuple[str, str]:
            p = run_workflow(
                "CASE-010",
                "I paid my instalment, but it still shows overdue.",
                db_path=app_db,
                kb_path=DEFAULT_KB_PATH,
                enable_llm=True,
                llm_client=OllamaClient(OllamaConfig(), client=_ScriptedSDK(_nominal_responses())),
                enable_approval=True,
                checkpoint_db_path=cp_db,
            )
            e = resume_approval_workflow(
                p.workflow_run_id,
                {
                    "run_id": p.workflow_run_id,
                    "decision": "edit_and_resubmit",
                    "edited_draft_text": (
                        "Our synthetic record shows your instalment is pending without a reference. "
                        "Please provide your payment reference number for verification."
                    ),
                },
                db_path=app_db,
                checkpoint_db_path=cp_db,
                kb_path=DEFAULT_KB_PATH,
            )
            a = resume_approval_workflow(
                p.workflow_run_id,
                {"run_id": p.workflow_run_id, "decision": "approve"},
                db_path=app_db,
                checkpoint_db_path=cp_db,
                kb_path=DEFAULT_KB_PATH,
            )
            return f"{p.workflow_status}->{e.workflow_status}->{a.workflow_status}", "Edited, revalidated, re-paused, and approved."

        run_case("edit_and_resubmit", "PENDING_APPROVAL->PENDING_APPROVAL->APPROVED", _edit_flow)

        # 11. Checkpoint recovery after application restart
        def _restart_flow() -> tuple[str, str]:
            p = run_workflow(
                "CASE-010",
                "I paid my instalment, but it still shows overdue.",
                db_path=app_db,
                kb_path=DEFAULT_KB_PATH,
                enable_llm=True,
                llm_client=OllamaClient(OllamaConfig(), client=_ScriptedSDK(_nominal_responses())),
                enable_approval=True,
                checkpoint_db_path=cp_db,
            )
            reloaded = get_pending_workflow_state(
                p.workflow_run_id,
                db_path=app_db,
                checkpoint_db_path=cp_db,
                kb_path=DEFAULT_KB_PATH,
            )
            if reloaded is None:
                return "MISSING_CHECKPOINT", "Checkpoint could not be reloaded."
            r = resume_approval_workflow(
                p.workflow_run_id,
                {"run_id": p.workflow_run_id, "decision": "approve"},
                db_path=app_db,
                checkpoint_db_path=cp_db,
                kb_path=DEFAULT_KB_PATH,
            )
            return r.workflow_status, "Recovered from SQLite checkpoint after simulated restart."

        run_case("checkpoint_recovery_after_restart", "APPROVED", _restart_flow)

    total = len(scenarios)
    successful = sum(1 for s in scenarios if s["handled_as_expected"])
    failed = total - successful
    times = [s["execution_time_s"] for s in scenarios]
    lat_summary = summarize_latencies(times)

    failure_categories: dict[str, int] = {}
    for s in scenarios:
        if not s["handled_as_expected"]:
            key = s["actual_status"]
            failure_categories[key] = failure_categories.get(key, 0) + 1

    return {
        "measurement_type": "deterministic_and_mocked_scenarios",
        "denominator_definition": (
            "handled_as_expected / total_scenarios (deliberately invalid inputs and simulated "
            "faults that terminate in their expected controlled failure state count as handled)"
        ),
        "total_executions": total,
        "successful_executions": successful,
        "failed_executions": failed,
        "success_rate": compute_reliability_rate(successful, total),
        "failure_categories": failure_categories,
        "average_execution_time_s": lat_summary["mean_s"],
        "median_execution_time_s": lat_summary["median_s"],
        "latency_summary": lat_summary,
        "scenarios": scenarios,
    }
