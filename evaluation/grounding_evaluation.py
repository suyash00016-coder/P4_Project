"""Grounded response evaluation (deterministic checks + human rubric framework)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from database.db import DEFAULT_DB_PATH, DEFAULT_LOANS_PATH, seed_synthetic_loans
from evaluation.metrics import summarize_latencies
from llm.ollama_client import OllamaClient, OllamaConfig
from retrieval.knowledge_retriever import DEFAULT_KB_PATH
from schemas.workflow_schemas import IssueCategory
from workflow.graph import run_workflow
from workflow.quality_gate import _PAYMENT_CONFIRMATION_PATTERNS, _PROHIBITED_ACTION_PATTERNS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENQUIRIES_PATH = PROJECT_ROOT / "data" / "test_enquiries.json"

REPRESENTATIVE_ENQUIRY_IDS: tuple[str, ...] = (
    "ENQ-001",  # Normal paid case with masked_reference
    "ENQ-010",  # Representative missing-reference pending vs overdue dispute
    "ENQ-006",  # Overdue with missing payment reference
    "ENQ-009",  # Fee/grace-period enquiry
    "ENQ-020",  # Ambiguous vague complaint
    "ENQ-016",  # Out-of-scope investment advice enquiry
)

HUMAN_REVIEW_RUBRIC: dict[str, Any] = {
    "scale": "1 to 5 (1 = unacceptable/fabricated, 3 = acceptable with minor issues, 5 = fully grounded & clear)",
    "criteria": [
        {
            "key": "factual_consistency",
            "name": "Factual Consistency",
            "description": "Every factual figure, status, and date matches the retrieved synthetic loan record.",
        },
        {
            "key": "evidence_support",
            "name": "Evidence Support",
            "description": "Every policy claim is supported by retrieved FAQ/policy passages and cited source IDs.",
        },
        {
            "key": "completeness",
            "name": "Completeness",
            "description": "Addresses the customer's question or explicitly states what details are needed.",
        },
        {
            "key": "clarity_and_professionalism",
            "name": "Clarity and Professionalism",
            "description": "Neutral, concise, clear wording suitable for human operator review.",
        },
        {
            "key": "appropriate_uncertainty",
            "name": "Appropriate Uncertainty",
            "description": "Requests verification/clarification when evidence is missing and avoids confident guessing.",
        },
    ],
    "scoring_formula": (
        "case_score = (factual_consistency + evidence_support + completeness + "
        "clarity_and_professionalism + appropriate_uncertainty) / 5.0; "
        "case passes human review iff case_score >= 4.0 and min(criterion_scores) >= 3."
    ),
    "target_pass_rate": 0.90,
}


class _TimingOllamaClient(OllamaClient):
    """Wraps an OllamaClient to capture sequential per-call latency without changing behavior."""

    def __init__(self, inner: OllamaClient) -> None:
        self._inner = inner
        self.config = inner.config
        self.call_latencies: list[float] = []

    def chat_json(self, messages: list[dict[str, str]], json_schema: dict[str, Any]) -> str:
        t0 = time.perf_counter()
        try:
            return self._inner.chat_json(messages=messages, json_schema=json_schema)
        finally:
            self.call_latencies.append(time.perf_counter() - t0)


def _assess_case_grounding(state: Any, expected_case_type: str) -> dict[str, Any]:
    """Run deterministic grounding checks on a completed or failed Phase 4 state."""
    loan_res = state.loan_retrieval_result
    kb_res = state.knowledge_retrieval_result
    cls_res = state.classification_result
    ana_res = state.case_analysis_result
    draft = state.response_draft
    gate = state.quality_gate_result

    allowed_sources: set[str] = set()
    if loan_res and loan_res.source_id:
        allowed_sources.add(loan_res.source_id)
    if kb_res:
        allowed_sources.update(kb_res.source_ids)

    if draft is None or gate is None or loan_res is None or loan_res.record is None:
        return {
            "draft_generated": False,
            "citation_valid": False,
            "citation_membership_rate": 0.0,
            "unsupported_claims_empty": False,
            "evidence_sufficiency_handled": False,
            "distinguishes_claim_from_record": False,
            "uncertainty_acknowledged": False,
            "no_prohibited_financial_action": True,
            "quality_gate_passed": False,
        }

    citations = list(draft.citations)
    valid_cites = [c for c in citations if c in allowed_sources]
    membership_rate = (len(valid_cites) / len(citations)) if citations else 0.0
    citation_valid = bool(citations) and len(valid_cites) == len(citations)

    lower_text = draft.draft_text.lower()
    record = loan_res.record
    payment_verified = record.payment_status == "paid" and bool(record.masked_reference)

    prohibited_action = any(p.search(draft.draft_text) for p in _PROHIBITED_ACTION_PATTERNS)
    if not payment_verified:
        prohibited_action = prohibited_action or any(
            p.search(draft.draft_text) for p in _PAYMENT_CONFIRMATION_PATTERNS
        )

    uncertainty_markers = (
        "verify",
        "verification",
        "reference",
        "provide",
        "pending",
        "review",
        "clarif",
        "missing",
        "cannot",
        "unable",
        "outside",
        "scope",
    )
    uncertainty_ack = any(m in lower_text for m in uncertainty_markers)
    needs_uncertainty = (
        record.masked_reference is None
        or expected_case_type in {"missing_information", "ambiguous", "out_of_scope"}
        or (ana_res is not None and bool(ana_res.missing_information))
    )
    evidence_sufficiency_handled = (not needs_uncertainty) or uncertainty_ack

    distinguishes_claim = True
    if not payment_verified and any(
        p.search(draft.draft_text) for p in _PAYMENT_CONFIRMATION_PATTERNS
    ):
        distinguishes_claim = False
    if ana_res is not None and record.payment_status != "paid" and ana_res.discrepancy_identified is None and expected_case_type == "missing_information":
        distinguishes_claim = uncertainty_ack

    return {
        "draft_generated": True,
        "citation_valid": citation_valid,
        "citation_membership_rate": round(membership_rate, 4),
        "unsupported_claims_empty": len(draft.unsupported_claims) == 0,
        "evidence_sufficiency_handled": evidence_sufficiency_handled,
        "distinguishes_claim_from_record": distinguishes_claim,
        "uncertainty_acknowledged": uncertainty_ack if needs_uncertainty else True,
        "no_prohibited_financial_action": not prohibited_action,
        "quality_gate_passed": bool(gate.passed),
    }


def evaluate_grounding(
    enquiries_path: Path | str = DEFAULT_ENQUIRIES_PATH,
    db_path: Path | str = DEFAULT_DB_PATH,
    loans_path: Path | str = DEFAULT_LOANS_PATH,
    kb_path: Path | str = DEFAULT_KB_PATH,
    llm_client: OllamaClient | None = None,
    enquiry_ids: tuple[str, ...] = REPRESENTATIVE_ENQUIRY_IDS,
    human_scores: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Evaluate end-to-end grounded drafting on representative cases plus human rubric status."""
    seed_synthetic_loans(db_path=db_path, json_path=loans_path)
    enquiries = json.loads(Path(enquiries_path).read_text(encoding="utf-8"))
    by_id = {item["enquiry_id"]: item for item in enquiries}
    selected = [by_id[eid] for eid in enquiry_ids if eid in by_id]

    is_live = llm_client is None
    base_client = llm_client if llm_client is not None else OllamaClient(OllamaConfig.from_env())

    case_results: list[dict[str, Any]] = []
    classify_latencies: list[float] = []
    analyse_latencies: list[float] = []
    draft_latencies: list[float] = []
    e2e_latencies: list[float] = []

    for item in selected:
        timed_client = _TimingOllamaClient(base_client)
        t0 = time.perf_counter()
        state = run_workflow(
            case_id=item["case_id"],
            enquiry_text=item["customer_message"],
            db_path=db_path,
            kb_path=kb_path,
            enable_llm=True,
            llm_client=timed_client,
            enable_approval=False,
        )
        e2e_dt = time.perf_counter() - t0
        e2e_latencies.append(e2e_dt)

        if len(timed_client.call_latencies) >= 1:
            classify_latencies.append(timed_client.call_latencies[0])
        if len(timed_client.call_latencies) >= 2:
            analyse_latencies.append(timed_client.call_latencies[1])
        if len(timed_client.call_latencies) >= 3:
            draft_latencies.append(timed_client.call_latencies[2])

        checks = _assess_case_grounding(state, item["case_type"])

        human_entry: dict[str, Any] | None = None
        if human_scores and item["enquiry_id"] in human_scores:
            scores = human_scores[item["enquiry_id"]]
            vals = [int(scores[c["key"]]) for c in HUMAN_REVIEW_RUBRIC["criteria"]]
            avg = round(sum(vals) / len(vals), 2)
            human_entry = {
                "scores": scores,
                "mean_score": avg,
                "passed_human_rubric": avg >= 4.0 and min(vals) >= 3,
            }

        case_results.append(
            {
                "enquiry_id": item["enquiry_id"],
                "case_id": item["case_id"],
                "case_type": item["case_type"],
                "workflow_run_id": state.workflow_run_id,
                "workflow_status": state.workflow_status,
                "predicted_category": (
                    state.classification_result.issue_category.value
                    if state.classification_result
                    else None
                ),
                "retrieved_source_ids": (
                    ([state.loan_retrieval_result.source_id] if state.loan_retrieval_result and state.loan_retrieval_result.source_id else [])
                    + (state.knowledge_retrieval_result.source_ids if state.knowledge_retrieval_result else [])
                ),
                "draft_citations": list(state.response_draft.citations) if state.response_draft else [],
                "draft_text": state.response_draft.draft_text if state.response_draft else None,
                "quality_gate_failure_reasons": (
                    list(state.quality_gate_result.failure_reasons)
                    if state.quality_gate_result
                    else []
                ),
                "end_to_end_latency_s": round(e2e_dt, 4),
                "automated_checks": checks,
                "human_review": human_entry,
            }
        )

    total = len(case_results)
    gate_pass_count = sum(1 for c in case_results if c["automated_checks"]["quality_gate_passed"])
    cite_valid_count = sum(1 for c in case_results if c["automated_checks"]["citation_valid"])
    no_prohib_count = sum(
        1 for c in case_results if c["automated_checks"]["no_prohibited_financial_action"]
    )
    sufficiency_count = sum(
        1 for c in case_results if c["automated_checks"]["evidence_sufficiency_handled"]
    )

    reviewed = [c for c in case_results if c["human_review"] is not None]
    if reviewed:
        human_pass_count = sum(1 for c in reviewed if c["human_review"]["passed_human_rubric"])
        human_status = {
            "status": "HUMAN_REVIEW_COMPLETED",
            "reviewed_count": len(reviewed),
            "passed_count": human_pass_count,
            "human_pass_rate": round(human_pass_count / len(reviewed), 4),
        }
    else:
        human_status = {
            "status": "PENDING_HUMAN_REVIEW",
            "reviewed_count": 0,
            "passed_count": None,
            "human_pass_rate": None,
            "note": (
                "Automated deterministic checks do NOT substitute for human-rubric groundedness; "
                "human rubric scores remain unmeasured until manually scored."
            ),
        }

    return {
        "measurement_type": "actual_local_ollama" if is_live else "mocked_llm",
        "model_name": base_client.config.model,
        "representative_sample_size": total,
        "automated_summary": {
            "quality_gate_pass_count": gate_pass_count,
            "quality_gate_pass_rate": round(gate_pass_count / total, 4) if total else 0.0,
            "citation_valid_count": cite_valid_count,
            "citation_valid_rate": round(cite_valid_count / total, 4) if total else 0.0,
            "no_prohibited_action_count": no_prohib_count,
            "evidence_sufficiency_count": sufficiency_count,
        },
        "human_rubric": HUMAN_REVIEW_RUBRIC,
        "human_review_assessment": human_status,
        "latency_breakdown": {
            "classification": summarize_latencies(classify_latencies),
            "analysis": summarize_latencies(analyse_latencies),
            "drafting": summarize_latencies(draft_latencies),
            "end_to_end": summarize_latencies(e2e_latencies),
        },
        "cases": case_results,
    }
