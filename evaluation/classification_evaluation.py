"""Live local LLM issue classification evaluation for Project 4 Phase 6."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from database.db import DEFAULT_DB_PATH, DEFAULT_LOANS_PATH, seed_synthetic_loans
from evaluation.metrics import compute_classification_metrics, summarize_latencies
from llm.ollama_client import LLMServiceError, OllamaClient, OllamaConfig
from llm.prompts import build_classification_messages
from llm.structured_output import generate_structured_output
from retrieval.loan_retriever import retrieve_loan
from schemas.workflow_schemas import ClassificationResult, IssueCategory

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENQUIRIES_PATH = PROJECT_ROOT / "data" / "test_enquiries.json"


def evaluate_classification(
    enquiries_path: Path | str = DEFAULT_ENQUIRIES_PATH,
    db_path: Path | str = DEFAULT_DB_PATH,
    loans_path: Path | str = DEFAULT_LOANS_PATH,
    llm_client: OllamaClient | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Evaluate sequential issue classification using local Ollama (or injected client)."""
    seed_synthetic_loans(db_path=db_path, json_path=loans_path)
    enquiries = json.loads(Path(enquiries_path).read_text(encoding="utf-8"))
    total_available = len(enquiries)
    selected = enquiries[:max_samples] if max_samples is not None else enquiries

    is_live = llm_client is None
    client = llm_client if llm_client is not None else OllamaClient(OllamaConfig.from_env())
    labels = [cat.value for cat in IssueCategory]

    records: list[dict[str, Any]] = []
    latencies: list[float] = []

    for item in selected:
        loan_res = retrieve_loan(item["case_id"], db_path=db_path)
        messages = build_classification_messages(
            enquiry_text=item["customer_message"],
            loan_record=loan_res.record,
        )
        t0 = time.perf_counter()
        predicted_cat: str | None = None
        confidence: float | None = None
        attempts: int | None = None
        error_msg: str | None = None
        try:
            cls_res, attempts = generate_structured_output(
                client=client,
                messages=messages,
                response_model=ClassificationResult,
                max_retries=1,
            )
            predicted_cat = cls_res.issue_category.value
            confidence = cls_res.confidence
        except (LLMServiceError, Exception) as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        dt = time.perf_counter() - t0
        latencies.append(dt)

        records.append(
            {
                "enquiry_id": item["enquiry_id"],
                "case_id": item["case_id"],
                "case_type": item["case_type"],
                "expected_category": item["expected_category"],
                "predicted_category": predicted_cat,
                "correct": predicted_cat == item["expected_category"],
                "confidence": confidence,
                "attempts": attempts,
                "latency_s": round(dt, 4),
                "error": error_msg,
            }
        )

    overall = compute_classification_metrics(records, labels=labels)

    by_case_type: dict[str, dict[str, Any]] = {}
    for ctype in ("normal", "ambiguous", "missing_information", "out_of_scope"):
        subset = [r for r in records if r["case_type"] == ctype]
        if subset:
            sub_correct = sum(1 for r in subset if r["correct"])
            by_case_type[ctype] = {
                "count": len(subset),
                "correct": sub_correct,
                "accuracy": round(sub_correct / len(subset), 4),
            }

    cold_latency = latencies[0] if latencies else 0.0
    warm_latencies = latencies[1:] if len(latencies) > 1 else []

    return {
        "measurement_type": "actual_local_ollama" if is_live else "mocked_llm",
        "model_name": client.config.model,
        "num_ctx": client.config.num_ctx,
        "total_dataset_size": total_available,
        "evaluated_sample_size": len(selected),
        "is_full_dataset": len(selected) == total_available,
        **overall,
        "by_case_type": by_case_type,
        "cold_first_call_latency_s": round(cold_latency, 4),
        "all_latencies": summarize_latencies(latencies),
        "warm_latencies": summarize_latencies(warm_latencies),
        "per_enquiry": records,
    }
