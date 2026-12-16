"""Deterministic knowledge retrieval evaluation against the 32 synthetic enquiries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evaluation.metrics import compute_retrieval_metrics_for_query
from retrieval.knowledge_retriever import DEFAULT_KB_PATH, retrieve_knowledge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENQUIRIES_PATH = PROJECT_ROOT / "data" / "test_enquiries.json"

PHASE2_BASELINE_HIT_AT_3 = 24
PHASE2_BASELINE_TOTAL = 32
PHASE2_BASELINE_RATE = 0.75


def evaluate_retrieval(
    enquiries_path: Path | str = DEFAULT_ENQUIRIES_PATH,
    kb_path: Path | str = DEFAULT_KB_PATH,
) -> dict[str, Any]:
    """Evaluate existing keyword retrieval across all synthetic enquiry test cases."""
    enquiries = json.loads(Path(enquiries_path).read_text(encoding="utf-8"))
    per_enquiry: list[dict[str, Any]] = []

    for item in enquiries:
        query = str(item["customer_message"])
        expected_ids = list(item.get("relevant_source_ids", []))
        res = retrieve_knowledge(query=query, top_k=3, kb_path=kb_path)
        m = compute_retrieval_metrics_for_query(res.source_ids, expected_ids, k=3)
        per_enquiry.append(
            {
                "enquiry_id": item["enquiry_id"],
                "case_id": item["case_id"],
                "case_type": item["case_type"],
                "retrieved_source_ids": res.source_ids,
                "expected_source_ids": expected_ids,
                "relevant_retrieved": m["relevant_retrieved"],
                "hit_at_1": m["hit_at_1"],
                "hit_at_3": m["hit_at_3"],
                "recall_at_3": m["recall_at_3"],
                "reciprocal_rank": m["reciprocal_rank"],
                "no_result": m["no_result"],
            }
        )

    total = len(per_enquiry)
    hit1_count = sum(1 for r in per_enquiry if r["hit_at_1"] == 1.0)
    hit3_count = sum(1 for r in per_enquiry if r["hit_at_3"] == 1.0)
    no_res_count = sum(1 for r in per_enquiry if r["no_result"])

    hit_at_1 = round(hit1_count / total, 4) if total else 0.0
    hit_at_3 = round(hit3_count / total, 4) if total else 0.0
    recall_at_3 = round(sum(r["recall_at_3"] for r in per_enquiry) / total, 4) if total else 0.0
    mrr = round(sum(r["reciprocal_rank"] for r in per_enquiry) / total, 4) if total else 0.0
    no_result_rate = round(no_res_count / total, 4) if total else 0.0

    by_case_type: dict[str, dict[str, Any]] = {}
    for ctype in sorted({r["case_type"] for r in per_enquiry}):
        subset = [r for r in per_enquiry if r["case_type"] == ctype]
        n = len(subset)
        by_case_type[ctype] = {
            "count": n,
            "hit_at_3": round(sum(r["hit_at_3"] for r in subset) / n, 4),
            "recall_at_3": round(sum(r["recall_at_3"] for r in subset) / n, 4),
            "mrr": round(sum(r["reciprocal_rank"] for r in subset) / n, 4),
        }

    return {
        "measurement_type": "deterministic",
        "total_enquiries": total,
        "hit_at_1": hit_at_1,
        "hit_at_1_count": hit1_count,
        "hit_at_3": hit_at_3,
        "hit_at_3_count": hit3_count,
        "recall_at_3": recall_at_3,
        "mrr": mrr,
        "no_result_rate": no_result_rate,
        "no_result_count": no_res_count,
        "phase2_baseline_comparison": {
            "baseline_hit_at_3_count": PHASE2_BASELINE_HIT_AT_3,
            "baseline_total": PHASE2_BASELINE_TOTAL,
            "baseline_hit_at_3_rate": PHASE2_BASELINE_RATE,
            "delta_hit_at_3_count": hit3_count - PHASE2_BASELINE_HIT_AT_3,
            "matches_phase2_baseline": (
                hit3_count == PHASE2_BASELINE_HIT_AT_3 and total == PHASE2_BASELINE_TOTAL
            ),
        },
        "by_case_type": by_case_type,
        "per_enquiry": per_enquiry,
    }
