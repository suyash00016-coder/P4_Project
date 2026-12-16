"""Pure deterministic metric calculations for Phase 6 evaluation."""

from __future__ import annotations

import math
from typing import Any, Sequence


def compute_retrieval_metrics_for_query(
    retrieved_ids: Sequence[str],
    expected_ids: Sequence[str],
    k: int = 3,
) -> dict[str, Any]:
    """Compute Hit@1, Hit@k, Recall@k, Reciprocal Rank, and no-result flag."""
    top_k = list(retrieved_ids[:k])
    expected_set = set(expected_ids)
    no_result = len(top_k) == 0

    hit_at_1 = 1.0 if (top_k and top_k[0] in expected_set) else 0.0
    matched = [sid for sid in top_k if sid in expected_set]
    hit_at_k = 1.0 if matched else 0.0
    recall_at_k = (len(set(matched)) / len(expected_set)) if expected_set else 0.0

    reciprocal_rank = 0.0
    for idx, sid in enumerate(top_k, start=1):
        if sid in expected_set:
            reciprocal_rank = 1.0 / idx
            break

    return {
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_k,
        "recall_at_3": round(recall_at_k, 4),
        "reciprocal_rank": round(reciprocal_rank, 4),
        "no_result": no_result,
        "relevant_retrieved": bool(matched),
    }


def compute_classification_metrics(
    records: Sequence[dict[str, Any]],
    labels: Sequence[str],
) -> dict[str, Any]:
    """Compute overall accuracy, confusion matrix, per-label P/R/F1, and macro-F1."""
    total = len(records)
    valid_records = [r for r in records if r.get("predicted_category") is not None]
    invalid_count = total - len(valid_records)
    correct = sum(
        1 for r in valid_records if r["predicted_category"] == r["expected_category"]
    )
    accuracy = (correct / total) if total > 0 else 0.0
    invalid_rate = (invalid_count / total) if total > 0 else 0.0

    label_list = list(labels)
    confusion: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in [*label_list, "__INVALID__"]}
        for exp in label_list
    }
    for r in records:
        exp = str(r["expected_category"])
        pred = str(r["predicted_category"]) if r.get("predicted_category") else "__INVALID__"
        if exp not in confusion:
            confusion[exp] = {p: 0 for p in [*label_list, "__INVALID__"]}
        if pred not in confusion[exp]:
            confusion[exp][pred] = 0
        confusion[exp][pred] += 1

    per_category: dict[str, dict[str, Any]] = {}
    f1_for_supported: list[float] = []
    for label in label_list:
        tp = confusion.get(label, {}).get(label, 0)
        support = sum(confusion.get(label, {}).values())
        fn = support - tp
        fp = sum(
            confusion.get(other_exp, {}).get(label, 0)
            for other_exp in confusion
            if other_exp != label
        )
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_category[label] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            f1_for_supported.append(f1)

    macro_f1 = (sum(f1_for_supported) / len(f1_for_supported)) if f1_for_supported else 0.0

    return {
        "total": total,
        "valid_structured_count": len(valid_records),
        "invalid_structured_count": invalid_count,
        "invalid_structured_rate": round(invalid_rate, 4),
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_category": per_category,
        "confusion_matrix": confusion,
    }


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) for a non-empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def summarize_latencies(values: Sequence[float]) -> dict[str, Any]:
    """Return count, mean, median (p50), p95, min, and max latency in seconds."""
    if not values:
        return {
            "count": 0,
            "mean_s": 0.0,
            "median_s": 0.0,
            "p95_s": 0.0,
            "min_s": 0.0,
            "max_s": 0.0,
        }
    floats = [float(v) for v in values]
    return {
        "count": len(floats),
        "mean_s": round(sum(floats) / len(floats), 4),
        "median_s": round(percentile(floats, 50.0), 4),
        "p95_s": round(percentile(floats, 95.0), 4),
        "min_s": round(min(floats), 4),
        "max_s": round(max(floats), 4),
    }


def compute_reliability_rate(successful: int, total: int) -> float:
    """Return success rate in [0.0, 1.0]."""
    if total <= 0:
        return 0.0
    return round(successful / total, 4)
