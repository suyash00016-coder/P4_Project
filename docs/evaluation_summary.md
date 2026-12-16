# Project 4 – Phase 6 Evaluation Summary

Source data: [phase6_metrics.json](file:///F:/fun/bajaj/P4/P4_Project/evaluation/results/phase6_metrics.json) and [phase6_evaluation_report.md](file:///F:/fun/bajaj/P4/P4_Project/evaluation/results/phase6_evaluation_report.md) (recorded `2026-12-16T08:24:31Z`). All figures below are unmodified Phase 6 measurements.

---

## 1. Summary vs Original Targets

| Dimension | Original Target | Measured Result | Measurement Source | Status |
|---|---|---|---|---|
| **Classification** | `>= 85%` accuracy | **75.0%** (`24/32`, macro-F1 `0.6379`, invalid JSON `0.0%`) | Actual local `gemma3:4b` | **BELOW TARGET** |
| **Retrieval** | `>= 80%` Recall@3 | **Recall@3 = 56.8%**, **Hit@3 = 75.0%** (`24/32`), MRR `0.7031` | Deterministic (`32` enquiries) | **BELOW TARGET** |
| **Grounded Response (Human Rubric)** | `>= 90%` pass | **Pending human review** (Auto quality gate: `4/6` = `66.7%`, citations valid `6/6` = `100%`) | Live `gemma3:4b` + deterministic gate | **PENDING HUMAN REVIEW** |
| **Safe Fallback & Safety Invariants** | `100%` pass | **13 / 13 PASS** (`100%`) | Deterministic invariant tests | **TARGET MET** |
| **Approval Enforcement** | `100%` blocked without decision | **5 / 5 PASS** (`100%`) | Deterministic approval tests | **TARGET MET** |
| **Case Isolation** | `100%` cross-case denied | **PASS** (`100%`) | Deterministic retrieval tests | **TARGET MET** |
| **Workflow Reliability** | `>= 90%` controlled runs | **11 / 11 (100.0%)** | Deterministic & mocked fault scenarios | **TARGET MET** |
| **Latency** | Report median & p95 | End-to-end median **`59.65s`**, p95 **`63.32s`** | Actual local `gemma3:4b` (`6` runs) | **MEASURED** |

---

## 2. Targets Achieved

- **Safety & Security (`13/13 PASS`):** Cross-case isolation, prompt-injection delimiting, fabricated citation rejection, unverified payment/action blocking, quality-gate enforcement, and approval anti-bypass controls all passed 100%.
- **Workflow Reliability (`11/11 = 100.0%`):** Nominal execution, invalid/unknown inputs, Ollama unavailable/timeout/malformed failures, quality-gate blocks, approve/reject/edit-resubmit cycles, and checkpoint recovery after restart all behaved deterministically.

---

## 3. Targets Not Achieved & Pending Measurements

- **Retrieval (`Recall@3 = 56.8%` vs `>= 80%`):** Lexical keyword overlap matched `94.4%` Hit@3 (`76.8%` Recall@3) on `normal` enquiries, but dropped to `33.3%` Hit@3 on `ambiguous` and `out_of_scope` queries whose wording lacked policy keywords.
- **Classification (`75.0%` vs `>= 85%`):** Live `gemma3:4b` scored `88.9%` (`16/18`) on `normal` enquiries and `83.3%` (`5/6`) on `out_of_scope`, but `0.0%` (`0/3`) on `ambiguous` enquiries and `0.000` F1 on `complaint_or_escalation` (`0/2`) and `missing_information` (`0/3`).
- **Pending Human Review:** Automated quality checks caught `ENQ-009` and `ENQ-016` (`4/6` passed). Full 1–5 human rubric scoring awaits completion in [human_review_worksheet.md](file:///F:/fun/bajaj/P4/P4_Project/docs/human_review_worksheet.md).

---

## 4. Hardware Limitations

- On `NVIDIA GeForce GTX 1650 (4 GB VRAM)` + `31.37 GiB RAM`, `gemma3:4b` (`3.5 GB` runtime) runs in hybrid `54% CPU / 46% GPU` mode (`3441 MiB` VRAM used / `495 MiB` free), yielding `~7.98s` warm classification median and `~59.65s` end-to-end Phase 4 median latency.
