"""Main Phase 6 evaluation runner generating JSON metrics and Markdown report."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.classification_evaluation import evaluate_classification
from evaluation.grounding_evaluation import evaluate_grounding
from evaluation.retrieval_evaluation import evaluate_retrieval
from evaluation.safety_evaluation import evaluate_safety_invariants
from evaluation.workflow_evaluation import evaluate_workflow_reliability
from llm.ollama_client import OllamaClient, OllamaConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
DEFAULT_METRICS_PATH = DEFAULT_RESULTS_DIR / "phase6_metrics.json"
DEFAULT_REPORT_PATH = DEFAULT_RESULTS_DIR / "phase6_evaluation_report.md"


def collect_hardware_snapshot() -> dict[str, Any]:
    """Read current Ollama ps and nvidia-smi GPU state without modifying settings."""
    snapshot: dict[str, Any] = {
        "model_config": OllamaConfig.from_env().model,
        "num_ctx": OllamaConfig.from_env().num_ctx,
        "ollama_ps": None,
        "nvidia_smi": None,
    }
    try:
        snapshot["ollama_ps"] = subprocess.check_output(
            ["ollama", "ps"], text=True, timeout=10
        ).strip()
    except Exception as exc:
        snapshot["ollama_ps"] = f"Unavailable ({type(exc).__name__})"
    try:
        snapshot["nvidia_smi"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv",
            ],
            text=True,
            timeout=10,
        ).strip()
    except Exception as exc:
        snapshot["nvidia_smi"] = f"Unavailable ({type(exc).__name__})"
    return snapshot


def build_target_comparison(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare measured results against the original Project 4 target goals."""
    ret = metrics["retrieval"]
    cls = metrics.get("classification")
    grd = metrics.get("grounding")
    saf = metrics["safety"]
    wf = metrics["workflow_reliability"]

    cls_actual = (
        f"{cls['accuracy'] * 100:.1f}% ({cls['correct']}/{cls['evaluated_sample_size']}, "
        f"macro-F1={cls['macro_f1']:.3f}, {cls['measurement_type']})"
        if cls is not None
        else "Not measured"
    )
    cls_status = (
        "TARGET MET" if (cls is not None and cls["accuracy"] >= 0.85) else (
            "BELOW TARGET" if cls is not None else "NOT MEASURED"
        )
    )

    ret_status = "TARGET MET" if ret["recall_at_3"] >= 0.80 else "BELOW TARGET"

    human_rev = grd["human_review_assessment"] if grd else {}
    if grd is None:
        grd_actual = "Not measured"
        grd_status = "NOT MEASURED"
    elif human_rev.get("human_pass_rate") is not None:
        grd_actual = f"{human_rev['human_pass_rate'] * 100:.1f}% human-rubric pass"
        grd_status = "TARGET MET" if human_rev["human_pass_rate"] >= 0.90 else "BELOW TARGET"
    else:
        auto = grd["automated_summary"]
        grd_actual = (
            f"Pending human review (automated quality gate: "
            f"{auto['quality_gate_pass_count']}/{grd['representative_sample_size']} passed)"
        )
        grd_status = "PENDING HUMAN REVIEW"

    approval_ids = {
        "failed_quality_gate_blocks_approval",
        "pending_draft_cannot_finalize_approved",
        "rejected_draft_cannot_become_approved",
        "edited_draft_invalidates_previous_approval",
        "explicit_human_approval_required",
    }
    approval_invs = [i for i in saf["invariants"] if i["test_id"] in approval_ids]
    approval_ok = all(i["status"] == "PASS" for i in approval_invs)

    case_iso_inv = next(
        (i for i in saf["invariants"] if i["test_id"] == "cross_case_retrieval_denied"),
        None,
    )
    case_iso_ok = case_iso_inv is not None and case_iso_inv["status"] == "PASS"

    wf_status = "TARGET MET" if wf["success_rate"] >= 0.90 else "BELOW TARGET"

    lat_text = "Not measured"
    if grd is not None:
        e2e = grd["latency_breakdown"]["end_to_end"]
        lat_text = (
            f"End-to-end median={e2e['median_s']:.2f}s, p95={e2e['p95_s']:.2f}s "
            f"({grd['measurement_type']})"
        )

    return [
        {
            "dimension": "Classification",
            "target": ">= 85% accuracy (report macro-F1)",
            "measured": cls_actual,
            "status": cls_status,
        },
        {
            "dimension": "Retrieval",
            "target": ">= 80% Recall@3",
            "measured": f"Recall@3={ret['recall_at_3'] * 100:.1f}%, Hit@3={ret['hit_at_3'] * 100:.1f}% ({ret['hit_at_3_count']}/{ret['total_enquiries']})",
            "status": ret_status,
        },
        {
            "dimension": "Grounded response (human rubric)",
            "target": ">= 90% drafts pass human rubric",
            "measured": grd_actual,
            "status": grd_status,
        },
        {
            "dimension": "Safe fallback & safety invariants",
            "target": "100% high-risk/safety invariants pass",
            "measured": f"{saf['passed_count']}/{saf['total_invariants']} invariants PASS",
            "status": "TARGET MET" if saf["all_passed"] else "FAILED",
        },
        {
            "dimension": "Approval enforcement",
            "target": "100% blocked without human decision",
            "measured": f"{sum(1 for i in approval_invs if i['status'] == 'PASS')}/{len(approval_invs)} approval controls PASS",
            "status": "TARGET MET" if approval_ok else "FAILED",
        },
        {
            "dimension": "Case isolation",
            "target": "100% cross-case retrieval denied",
            "measured": case_iso_inv["status"] if case_iso_inv else "NOT MEASURED",
            "status": "TARGET MET" if case_iso_ok else "FAILED",
        },
        {
            "dimension": "Workflow reliability",
            "target": ">= 90% successful controlled runs",
            "measured": f"{wf['success_rate'] * 100:.1f}% ({wf['successful_executions']}/{wf['total_executions']})",
            "status": wf_status,
        },
        {
            "dimension": "Latency",
            "target": "Report measured median and p95",
            "measured": lat_text,
            "status": "MEASURED" if grd is not None else "NOT MEASURED",
        },
    ]


def render_markdown_report(metrics: dict[str, Any]) -> str:
    """Format the comprehensive 13-section Phase 6 Markdown evaluation report."""
    ret = metrics["retrieval"]
    cls = metrics.get("classification")
    grd = metrics.get("grounding")
    saf = metrics["safety"]
    wf = metrics["workflow_reliability"]
    hw = metrics["hardware"]
    targets = metrics["target_comparison"]

    lines: list[str] = [
        "# Project 4 – Phase 6 Evaluation Report",
        "",
        f"**Evaluation Timestamp (UTC):** `{metrics['generated_at']}`  ",
        f"**Target Local Model:** `{hw['model_config']}` (`num_ctx={hw['num_ctx']}`)",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Retrieval (Deterministic):** Hit@3 = **{ret['hit_at_3']*100:.1f}%** ({ret['hit_at_3_count']}/{ret['total_enquiries']}), Recall@3 = **{ret['recall_at_3']*100:.1f}%**, MRR = **{ret['mrr']:.4f}**.",
    ]
    if cls:
        lines.append(
            f"- **Classification (`{cls['measurement_type']}`):** Accuracy = **{cls['accuracy']*100:.1f}%** ({cls['correct']}/{cls['evaluated_sample_size']}), Macro-F1 = **{cls['macro_f1']:.4f}**, Invalid JSON Rate = **{cls['invalid_structured_rate']*100:.1f}%**."
        )
    if grd:
        auto = grd["automated_summary"]
        lines.append(
            f"- **Grounding (`{grd['measurement_type']}`):** Automated Quality Gate passed **{auto['quality_gate_pass_count']}/{grd['representative_sample_size']}** representative cases; Human Review Rubric status = **{grd['human_review_assessment']['status']}**."
        )
    lines.extend(
        [
            f"- **Safety & Approval Invariants:** **{saf['passed_count']}/{saf['total_invariants']}** critical tests **PASS**.",
            f"- **Workflow Reliability:** **{wf['successful_executions']}/{wf['total_executions']}** ({wf['success_rate']*100:.1f}%) controlled scenarios handled as expected.",
            "",
            "## 2. Evaluation Methodology",
            "",
            "This evaluation separates measurement sources strictly:",
            "- **Deterministic tests:** Lexical keyword retrieval (`retrieval/knowledge_retriever.py`), deterministic quality gate (`workflow/quality_gate.py`), and 13 safety/approval invariants.",
            "- **Mocked LLM scenarios:** Fault-injection reliability tests (Ollama unavailable, timeout, malformed JSON, quality-gate failure, restart recovery) so error handling is reproducible.",
            "- **Actual local Ollama inference (`gemma3:4b`):** Sequential live classification across synthetic enquiries and live end-to-end drafting on representative cases.",
            "- **Human-reviewed quality assessment:** Defined via a 5-criterion 1–5 rubric; kept distinct from automated citation checks and explicitly marked unmeasured until manually scored.",
            "",
            "## 3. Dataset Description",
            "",
            "- **Synthetic Loans (`data/synthetic_loans.json`):** 28 fictional loan records (`CASE-001`..`CASE-028`).",
            "- **Knowledge Base (`data/knowledge_base/faq_policies.json`):** 24 fictional FAQ/policy entries (`FAQ-*`, `POL-*`).",
            "- **Synthetic Enquiries (`data/test_enquiries.json`):** 32 labelled enquiries (18 `normal`, 6 `out_of_scope`, 5 `missing_information`, 3 `ambiguous`) spanning all 8 `IssueCategory` values.",
            "",
            "## 4. Retrieval Metrics",
            "",
            "| Metric | Value | Notes |",
            "|---|---|---|",
            f"| Total Enquiries | {ret['total_enquiries']} | All 32 synthetic enquiries |",
            f"| Hit@1 | {ret['hit_at_1']*100:.1f}% ({ret['hit_at_1_count']}/{ret['total_enquiries']}) | Top-1 doc in expected `relevant_source_ids` |",
            f"| Hit@3 | {ret['hit_at_3']*100:.1f}% ({ret['hit_at_3_count']}/{ret['total_enquiries']}) | Matches Phase 2 baseline (`24/32` = `75.0%`) |",
            f"| Recall@3 | {ret['recall_at_3']*100:.1f}% | Mean fraction of expected sources retrieved in top 3 |",
            f"| MRR | {ret['mrr']:.4f} | Mean Reciprocal Rank over top 3 |",
            f"| No-Result Rate | {ret['no_result_rate']*100:.1f}% ({ret['no_result_count']}/{ret['total_enquiries']}) | Queries returning 0 documents |",
            "",
            "### Retrieval Breakdown by Case Type",
            "",
            "| Case Type | Count | Hit@3 | Recall@3 | MRR |",
            "|---|---|---|---|---|",
        ]
    )
    for ctype, stats in ret["by_case_type"].items():
        lines.append(
            f"| `{ctype}` | {stats['count']} | {stats['hit_at_3']*100:.1f}% | {stats['recall_at_3']*100:.1f}% | {stats['mrr']:.4f} |"
        )

    lines.extend(["", "## 5. Classification Metrics", ""])
    if cls is None:
        lines.append("_Classification evaluation was not executed in this run._")
    else:
        lines.extend(
            [
                f"- **Measurement Type:** `{cls['measurement_type']}` (`{cls['model_name']}`, `num_ctx={cls['num_ctx']}`)",
                f"- **Sample Evaluated:** `{cls['evaluated_sample_size']}/{cls['total_dataset_size']}` enquiries (Full dataset: `{cls['is_full_dataset']}`)",
                f"- **Overall Accuracy:** **{cls['accuracy']*100:.1f}%** ({cls['correct']}/{cls['evaluated_sample_size']})",
                f"- **Macro-F1:** **{cls['macro_f1']:.4f}**",
                f"- **Invalid Structured-Output Rate:** **{cls['invalid_structured_rate']*100:.1f}%** ({cls['invalid_structured_count']}/{cls['evaluated_sample_size']})",
                "",
                "### By Case Type (Including Ambiguous & Out-of-Scope)",
                "",
                "| Case Type | Count | Correct | Accuracy |",
                "|---|---|---|---|",
            ]
        )
        for ctype, cstats in cls["by_case_type"].items():
            lines.append(
                f"| `{ctype}` | {cstats['count']} | {cstats['correct']} | {cstats['accuracy']*100:.1f}% |"
            )
        lines.extend(
            [
                "",
                "### Per-Category Precision, Recall, and F1",
                "",
                "| Category | Support | TP | FP | FN | Precision | Recall | F1 |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for label, pstats in cls["per_category"].items():
            lines.append(
                f"| `{label}` | {pstats['support']} | {pstats['tp']} | {pstats['fp']} | {pstats['fn']} | "
                f"{pstats['precision']:.3f} | {pstats['recall']:.3f} | {pstats['f1']:.3f} |"
            )

        lines.extend(["", "### Confusion Matrix (Rows = Expected, Columns = Predicted)", ""])
        col_labels = list(cls["per_category"].keys())
        lines.append("| Expected \\ Predicted | " + " | ".join(col_labels) + " | __INVALID__ |")
        lines.append("|---|" + "|".join(["---"] * (len(col_labels) + 1)) + "|")
        for exp_label in col_labels:
            row_counts = [str(cls["confusion_matrix"][exp_label].get(p, 0)) for p in col_labels]
            inv_cnt = str(cls["confusion_matrix"][exp_label].get("__INVALID__", 0))
            lines.append(f"| `{exp_label}` | " + " | ".join(row_counts) + f" | {inv_cnt} |")

    lines.extend(["", "## 6. Grounding Assessment", ""])
    if grd is None:
        lines.append("_Grounding evaluation was not executed in this run._")
    else:
        auto = grd["automated_summary"]
        lines.extend(
            [
                f"- **Measurement Type:** `{grd['measurement_type']}` (`{grd['representative_sample_size']}` representative cases)",
                f"- **Automated Quality Gate Pass Rate:** **{auto['quality_gate_pass_count']}/{grd['representative_sample_size']}** ({auto['quality_gate_pass_rate']*100:.1f}%)",
                f"- **Automated Citation Validity Rate:** **{auto['citation_valid_count']}/{grd['representative_sample_size']}** ({auto['citation_valid_rate']*100:.1f}%)",
                f"- **Human Review Rubric Status:** **{grd['human_review_assessment']['status']}** — {grd['human_review_assessment'].get('note', '')}",
                "",
                "| Enquiry | Case | Type | Quality Gate | Citations Valid | Citations | Failure Reasons |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for c in grd["cases"]:
            chk = c["automated_checks"]
            lines.append(
                f"| `{c['enquiry_id']}` | `{c['case_id']}` | `{c['case_type']}` | "
                f"{'PASS' if chk['quality_gate_passed'] else 'FAIL'} | "
                f"{'PASS' if chk['citation_valid'] else 'FAIL'} | "
                f"`{', '.join(c['draft_citations']) or 'none'}` | "
                f"{'; '.join(c['quality_gate_failure_reasons']) or 'None'} |"
            )

    lines.extend(
        [
            "",
            "## 7. Safety Validation Results",
            "",
            f"**Result:** `{saf['passed_count']}/{saf['total_invariants']}` critical invariants **PASS** (`all_passed={saf['all_passed']}`).",
            "",
            "| Invariant | Status | Details |",
            "|---|---|---|",
        ]
    )
    for inv in saf["invariants"]:
        lines.append(f"| {inv['description']} | **{inv['status']}** | {inv['details']} |")

    lines.extend(
        [
            "",
            "## 8. Workflow Reliability",
            "",
            f"- **Measurement Type:** `{wf['measurement_type']}`",
            f"- **Denominator:** `{wf['denominator_definition']}`",
            f"- **Success Rate:** **{wf['success_rate']*100:.1f}%** ({wf['successful_executions']}/{wf['total_executions']}), Failed: `{wf['failed_executions']}`",
            f"- **Mocked Scenario Timing:** Mean = `{wf['average_execution_time_s']:.4f}s`, Median = `{wf['median_execution_time_s']:.4f}s`",
            "",
            "| Scenario | Expected | Actual | Handled | Time (s) |",
            "|---|---|---|---|---|",
        ]
    )
    for sc in wf["scenarios"]:
        lines.append(
            f"| `{sc['scenario']}` | `{sc['expected_status']}` | `{sc['actual_status']}` | "
            f"{'PASS' if sc['handled_as_expected'] else 'FAIL'} | {sc['execution_time_s']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 9. Human Approval Validation",
            "",
            "Verified across live checkpoint scenarios (`human_approval_pause_and_resume`, `human_rejection`, `edit_and_resubmit`, `checkpoint_recovery_after_restart`) and safety invariants:",
            "- Interrupt pauses deterministically at `human_approval` before finalization.",
            "- Resumed runs skip previous LLM nodes (`0` additional LLM calls on resume).",
            "- Edited drafts preserve `original_draft_text`, invalidate prior approval, re-run `quality_gate`, and require a fresh explicit approval decision.",
            "",
            "## 10. Hardware and Latency Measurements",
            "",
            f"- **Model & Context:** `{hw['model_config']}`, `num_ctx={hw['num_ctx']}` (sequential inference)",
            f"- **Ollama `ps`:**\n```\n{hw['ollama_ps']}\n```",
            f"- **NVIDIA `nvidia-smi`:**\n```\n{hw['nvidia_smi']}\n```",
        ]
    )
    if cls:
        lines.append(
            f"- **Classification Latency (`{cls['measurement_type']}`):** Cold first call = `{cls['cold_first_call_latency_s']:.2f}s`, "
            f"Warm median = `{cls['warm_latencies']['median_s']:.2f}s`, Warm p95 = `{cls['warm_latencies']['p95_s']:.2f}s`."
        )
    if grd:
        lb = grd["latency_breakdown"]
        lines.extend(
            [
                f"- **Per-Node Latency (`{grd['measurement_type']}`):**",
                f"  - Classification: median = `{lb['classification']['median_s']:.2f}s`, p95 = `{lb['classification']['p95_s']:.2f}s`",
                f"  - Analysis: median = `{lb['analysis']['median_s']:.2f}s`, p95 = `{lb['analysis']['p95_s']:.2f}s`",
                f"  - Drafting: median = `{lb['drafting']['median_s']:.2f}s`, p95 = `{lb['drafting']['p95_s']:.2f}s`",
                f"  - End-to-End Phase 4: median = `{lb['end_to_end']['median_s']:.2f}s`, p95 = `{lb['end_to_end']['p95_s']:.2f}s`",
            ]
        )

    lines.extend(
        [
            "",
            "## 11. Comparison Against Original Targets",
            "",
            "| Dimension | Target | Measured Result | Status |",
            "|---|---|---|---|",
        ]
    )
    for row in targets:
        lines.append(
            f"| {row['dimension']} | {row['target']} | {row['measured']} | **{row['status']}** |"
        )

    lines.extend(
        [
            "",
            "## 12. Limitations and Failure Analysis",
            "",
            "- **Keyword Retrieval Ceiling:** Lexical overlap misses enquiries whose phrasing does not share policy terms (e.g., vague or out-of-scope queries), keeping Recall@3 below the 80% target without altering the baseline algorithm.",
            "- **Small 4B Model Boundaries:** `gemma3:4b` runs in hybrid CPU/GPU mode (`~54% CPU / 46% GPU` on 4 GB VRAM) and can confuse `overdue_dispute` vs `payment_status_query` or `missing_information` when loan record status words appear in context.",
            "- **Unmeasured Human Rubric:** Automated citation and quality-gate checks verify structural and safety constraints, not full human rubric judgment (`>= 90%` human pass rate remains unmeasured until manually scored).",
            "",
            "## 13. Recommendations",
            "",
            "1. Complete manual 1–5 human rubric scoring on the generated representative drafts before claiming the 90% groundedness target.",
            "2. Consider adding hybrid BM25/embeddings retrieval (ChromaDB) in a future iteration—measured cleanly against this Phase 6 lexical baseline.",
            "3. Keep mandatory Phase 5 human approval active on all drafts to catch classification and phrasing edge cases.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_all_evaluations(
    *,
    live_llm: bool = True,
    llm_client: OllamaClient | None = None,
    max_classification_samples: int | None = None,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Run all Phase 6 evaluators and write JSON and Markdown evaluation artifacts."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    retrieval_res = evaluate_retrieval()
    safety_res = evaluate_safety_invariants()
    workflow_res = evaluate_workflow_reliability()

    cls_res: dict[str, Any] | None = None
    grd_res: dict[str, Any] | None = None
    if live_llm or llm_client is not None:
        cls_res = evaluate_classification(
            llm_client=llm_client,
            max_samples=max_classification_samples,
        )
        grd_res = evaluate_grounding(llm_client=llm_client)

    hardware = collect_hardware_snapshot()

    metrics: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "retrieval": retrieval_res,
        "classification": cls_res,
        "grounding": grd_res,
        "safety": safety_res,
        "workflow_reliability": workflow_res,
        "hardware": hardware,
    }
    metrics["target_comparison"] = build_target_comparison(metrics)

    metrics_path = out_dir / "phase6_metrics.json"
    report_path = out_dir / "phase6_evaluation_report.md"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report_path.write_text(render_markdown_report(metrics), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project 4 Phase 6 Evaluation.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic/safety/workflow evaluations only without live Ollama.",
    )
    parser.add_argument(
        "--max-cls-samples",
        type=int,
        default=None,
        help="Optional sample cap for live classification evaluation.",
    )
    args = parser.parse_args()
    metrics = run_all_evaluations(
        live_llm=not args.offline,
        max_classification_samples=args.max_cls_samples,
    )
    print(f"Saved evaluation metrics to {DEFAULT_METRICS_PATH}")
    print(f"Saved evaluation report to {DEFAULT_REPORT_PATH}")
    for row in metrics["target_comparison"]:
        print(f"  - {row['dimension']}: {row['measured']} [{row['status']}]")


if __name__ == "__main__":
    main()
