"""Automated tests for the Phase 6 evaluation framework and dashboard summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import app as p4_app
from evaluation.classification_evaluation import evaluate_classification
from evaluation.grounding_evaluation import evaluate_grounding
from evaluation.metrics import (
    compute_classification_metrics,
    compute_reliability_rate,
    compute_retrieval_metrics_for_query,
    percentile,
    summarize_latencies,
)
from evaluation.retrieval_evaluation import evaluate_retrieval
from evaluation.run_evaluation import (
    build_target_comparison,
    render_markdown_report,
    run_all_evaluations,
)
from evaluation.safety_evaluation import evaluate_safety_invariants
from evaluation.workflow_evaluation import evaluate_workflow_reliability
from llm.ollama_client import OllamaClient, OllamaConfig
from schemas.workflow_schemas import IssueCategory


class _MockEvalSDK:
    """Deterministic fake Ollama SDK responding cleanly to classification/analysis/draft."""

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        schema = kwargs.get("format") or {}
        title = schema.get("title", "")
        if title == "ClassificationResult":
            payload = {
                "issue_category": "payment_status_query",
                "rationale": "Mocked classification.",
                "confidence": 0.9,
                "urgency": "medium",
                "missing_details": ["payment_reference"],
            }
        elif title == "CaseAnalysisResult":
            payload = {
                "issue_category": "payment_status_query",
                "summary": "Mocked evidence-backed analysis.",
                "evidence": [{"source_id": "LOAN-CASE-010", "fact": "payment_status=pending"}],
                "discrepancy_identified": "Claimed paid vs pending.",
                "missing_information": ["Transaction reference"],
                "recommended_next_step": "Request payment reference for human verification.",
                "requires_human_review": True,
            }
        else:
            payload = {
                "draft_text": (
                    "Our synthetic loan record currently shows your instalment as pending without "
                    "a reference. Please provide your transaction reference so our team can verify it."
                ),
                "citations": ["FAQ-PAY-004"],
                "unsupported_claims": [],
                "approval_status": "pending",
            }
        return {"message": {"content": json.dumps(payload)}}


def test_retrieval_and_latency_metric_calculations() -> None:
    m1 = compute_retrieval_metrics_for_query(["A", "B", "C"], ["B", "D"], k=3)
    assert m1["hit_at_1"] == 0.0
    assert m1["hit_at_3"] == 1.0
    assert m1["recall_at_3"] == 0.5
    assert m1["reciprocal_rank"] == 0.5
    assert m1["no_result"] is False

    m_empty = compute_retrieval_metrics_for_query([], ["A"], k=3)
    assert m_empty["no_result"] is True
    assert m_empty["hit_at_3"] == 0.0

    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50.0) == 3.0
    assert summarize_latencies([])["count"] == 0
    lat = summarize_latencies([1.0, 3.0, 2.0])
    assert lat["median_s"] == 2.0
    assert lat["mean_s"] == 2.0
    assert compute_reliability_rate(9, 10) == 0.9
    assert compute_reliability_rate(0, 0) == 0.0


def test_classification_metric_calculations() -> None:
    labels = ["cat_a", "cat_b", "cat_c"]
    records = [
        {"expected_category": "cat_a", "predicted_category": "cat_a"},
        {"expected_category": "cat_a", "predicted_category": "cat_b"},
        {"expected_category": "cat_b", "predicted_category": "cat_b"},
        {"expected_category": "cat_c", "predicted_category": None},
    ]
    res = compute_classification_metrics(records, labels=labels)
    assert res["total"] == 4
    assert res["correct"] == 2
    assert res["accuracy"] == 0.5
    assert res["invalid_structured_count"] == 1
    assert res["invalid_structured_rate"] == 0.25
    assert res["confusion_matrix"]["cat_c"]["__INVALID__"] == 1
    assert res["per_category"]["cat_a"]["recall"] == 0.5
    assert res["per_category"]["cat_b"]["precision"] == 0.5


def test_retrieval_evaluation_exceeds_or_matches_phase2_baseline() -> None:
    res = evaluate_retrieval()
    assert res["total_enquiries"] == 32
    assert res["hit_at_3_count"] >= 24
    assert res["hit_at_3"] >= 0.75
    assert res["phase2_baseline_comparison"]["delta_hit_at_3_count"] >= 0
    assert len(res["per_enquiry"]) == 32


def test_classification_and_grounding_evaluations_with_mocked_llm(tmp_path: Path) -> None:
    db_path = tmp_path / "eval_mock.db"
    client = OllamaClient(OllamaConfig(model="gemma3:4b"), client=_MockEvalSDK())

    cls_res = evaluate_classification(db_path=db_path, llm_client=client, max_samples=4)
    assert cls_res["measurement_type"] == "mocked_llm"
    assert cls_res["evaluated_sample_size"] == 4
    assert cls_res["is_full_dataset"] is False

    grd_res = evaluate_grounding(
        db_path=db_path,
        llm_client=client,
        enquiry_ids=("ENQ-010", "ENQ-006"),
    )
    assert grd_res["representative_sample_size"] == 2
    assert grd_res["human_review_assessment"]["status"] == "PENDING_HUMAN_REVIEW"
    assert grd_res["automated_summary"]["citation_valid_count"] == 2

    # When explicit human scores are provided, rubric calculation activates
    scored_grd = evaluate_grounding(
        db_path=db_path,
        llm_client=client,
        enquiry_ids=("ENQ-010",),
        human_scores={
            "ENQ-010": {
                "factual_consistency": 5,
                "evidence_support": 5,
                "completeness": 4,
                "clarity_and_professionalism": 5,
                "appropriate_uncertainty": 5,
            }
        },
    )
    assert scored_grd["human_review_assessment"]["status"] == "HUMAN_REVIEW_COMPLETED"
    assert scored_grd["human_review_assessment"]["human_pass_rate"] == 1.0


def test_safety_and_workflow_reliability_evaluations() -> None:
    safety = evaluate_safety_invariants()
    assert safety["total_invariants"] == 13
    assert safety["passed_count"] == 13
    assert safety["all_passed"] is True

    wf = evaluate_workflow_reliability()
    assert wf["total_executions"] == 11
    assert wf["successful_executions"] == 11
    assert wf["failed_executions"] == 0
    assert wf["success_rate"] == 1.0


def test_report_generation_and_missing_incomplete_metrics(tmp_path: Path) -> None:
    # Missing metrics file handled gracefully by Streamlit helper
    missing_summary = p4_app.load_evaluation_summary(tmp_path / "nonexistent.json")
    assert missing_summary["status"] == "missing"
    assert missing_summary["classification"] == "Not measured"

    # Malformed metrics file handled gracefully
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{bad json", encoding="utf-8")
    bad_summary = p4_app.load_evaluation_summary(bad_file)
    assert bad_summary["status"] == "invalid"

    # Offline evaluation run omits live LLM metrics cleanly and marks them Not measured
    out_dir = tmp_path / "results"
    metrics = run_all_evaluations(live_llm=False, results_dir=out_dir)
    assert (out_dir / "phase6_metrics.json").exists()
    assert (out_dir / "phase6_evaluation_report.md").exists()
    assert metrics["classification"] is None
    assert metrics["grounding"] is None

    comparison = build_target_comparison(metrics)
    cls_row = next(r for r in comparison if r["dimension"] == "Classification")
    assert cls_row["status"] == "NOT MEASURED"

    md = render_markdown_report(metrics)
    assert "## 1. Executive Summary" in md
    assert "## 11. Comparison Against Original Targets" in md

    partial_summary = p4_app.load_evaluation_summary(out_dir / "phase6_metrics.json")
    assert partial_summary["status"] == "available"
    assert partial_summary["classification"] == "Not measured"
    assert partial_summary["grounding"] == "Not measured"
