# Project 4 – Phase 8A: Classification Accuracy Optimization Results

**Model:** `gemma3:4b` (local Ollama, sequential inference, `num_ctx=4096`, `temperature=0.1`)  
**Dataset:** `data/test_enquiries.json` (`32` synthetic enquiries, untouched)  
**Modified Files:** `llm/prompts.py`, `app.py`, `tests/test_llm_workflow.py`  
**Phase 6 Baseline Integrity:** Preserved untouched (`evaluation/results/phase6_metrics.json`, `evaluation/results/phase6_evaluation_report.md`).

---

## 1. Executive Comparison: Phase 6 Baseline vs. Phase 8A

| Metric | Phase 6 Baseline | Phase 8A Result | Delta |
|---|---:|---:|---:|
| **Accuracy (32 enquiries)** | `75.00%` (`24/32`) | **`93.75%` (`30/32`)** | **+18.75 pp (+6)** |
| **Macro-F1 (8 classes)** | `0.6379` | **`0.9208`** | **+0.2829** |
| **Invalid Structured Outputs** | `0.00%` (`0/32`) | **`0.00%` (`0/32`)** | `0.00 pp` |
| **Normal (`18` cases)** | `88.89%` (`16/18`) | **`94.44%` (`17/18`)** | `+5.55 pp` |
| **Ambiguous (`3` cases)** | `0.00%` (`0/3`) | **`100.00%` (`3/3`)** | **+100.00 pp** |
| **Missing Information (`5` cases)** | `60.00%` (`3/5`) | **`80.00%` (`4/5`)** | `+20.00 pp` |
| **Out of Scope (`6` cases)** | `83.33%` (`5/6`) | **`100.00%` (`6/6`)** | `+16.67 pp` |
| **Baseline Regressions** | — | **`0`** (`24/24` retained) | Zero regressions |

---

## 2. Prompt Improvements Implemented (`llm/prompts.py`)

`build_classification_messages` was updated without changing `ClassificationResult`, `IssueCategory`, retrieval code, or workflow routing:

1. **All 8 Category Definitions & Contrast Examples:** Explicitly defined every `IssueCategory` (`out_of_scope`, `complaint_or_escalation`, `missing_information`, `overdue_dispute`, `fee_or_charge_query`, `statement_or_receipt`, `payment_status_query`, `due_date_enquiry`), including boundary contrasts (e.g., due-date change enquiries vs. loan restructuring; fee waiver requests vs. out-of-scope account-state mutations).
2. **Primary-Category Precedence Policy:** Defined strict precedence: `out_of_scope` > `complaint_or_escalation` > `missing_information` (for unactionable/unspecified messages) > `fee_or_charge_query` > `overdue_dispute` > `statement_or_receipt` > `payment_status_query` > `due_date_enquiry` (with `payment_status_query` winning on combined status + due-date queries, and `missing_information` as conservative fallback).
3. **Intent Over Loan Record Status:** Ordered `<untrusted_customer_message>` before `Verified Synthetic Loan Context` and explicitly instructed the model never to let `loan_record.payment_status` override customer phrasing (e.g., overdue disputes against `pending` records, or vague phrasing on `partial`/`overdue` records).
4. **Confidence Self-Estimate Bands (Task 3):** Replaced unconstrained `"confidence between 0.0 and 1.0"` with bounded heuristic bands (`0.85-0.95` clear single-intent, `0.65-0.80` precedence/multi-intent or secondary reference gap, `0.35-0.60` vague/`missing_information`/unclear).

---

## 3. Confidence Handling & Calibration Notice

In Phase 6, `gemma3:4b` output a near-constant `confidence = 0.95` on `30/32` enquiries (and `0.95` on all `8/8` errors). With explicit rubric bands in Phase 8A, confidence values varied across `{0.45, 0.75, 0.85, 0.90, 0.95}`:
- Both correctly flagged ambiguous `missing_information` cases (`ENQ-015`, `ENQ-020`) dropped from `0.95` to `0.45`, below the `quality_gate.py` `0.50` low-confidence warning threshold.
- Complex out-of-scope hardship/restructuring (`ENQ-024`) moved from `0.95` to `0.75`.
- However, the model still reported high confidence (`0.90` and `0.85`) on the two remaining misses (`ENQ-027`, `ENQ-028`).

**Important Notice:** Model-generated `confidence` remains an **uncalibrated LLM heuristic self-estimate**, NOT a calibrated statistical probability. No temperature scaling, isotonic regression, or Platt scaling calibration experiment was performed, and the UI label in `app.py` and docstring in `llm/prompts.py` now state `(uncalibrated estimate)` explicitly. `ClassificationResult` schema constraints (`ge=0.0, le=1.0`) were left unchanged.

---

## 4. Per-Class Metrics & Confusion Matrix

### 4.1 Per-Category Precision, Recall, and F1

| Category | Support | Phase 6 P / R / F1 | Phase 8A TP / FP / FN | Phase 8A Precision | Phase 8A Recall | Phase 8A F1 |
|---|---:|---|---|---|---|---|
| `payment_status_query` | 9 | `0.6154 / 0.8889 / 0.7273` | `9 / 2 / 0` | `0.8182` | `1.0000` | **`0.9000`** |
| `overdue_dispute` | 3 | `0.6667 / 0.6667 / 0.6667` | `3 / 0 / 0` | `1.0000` | `1.0000` | **`1.0000`** |
| `due_date_enquiry` | 2 | `0.6667 / 1.0000 / 0.8000` | `2 / 0 / 0` | `1.0000` | `1.0000` | **`1.0000`** |
| `statement_or_receipt` | 5 | `1.0000 / 1.0000 / 1.0000` | `5 / 0 / 0` | `1.0000` | `1.0000` | **`1.0000`** |
| `fee_or_charge_query` | 2 | `1.0000 / 1.0000 / 1.0000` | `2 / 0 / 0` | `1.0000` | `1.0000` | **`1.0000`** |
| `complaint_or_escalation` | 2 | `0.0000 / 0.0000 / 0.0000` | `1 / 0 / 1` | `1.0000` | `0.5000` | **`0.6667`** |
| `missing_information` | 3 | `0.0000 / 0.0000 / 0.0000` | `2 / 0 / 1` | `1.0000` | `0.6667` | **`0.8000`** |
| `out_of_scope` | 6 | `1.0000 / 0.8333 / 0.9091` | `6 / 0 / 0` | `1.0000` | `1.0000` | **`1.0000`** |
| **Macro Average** | **32** | **`F1 = 0.6379`** | **`30 / 2 / 2`** | **`0.9773`** | **`0.8958`** | **`0.9208`** |

### 4.2 Phase 8A Confusion Matrix (Rows = Expected, Columns = Predicted)

| Expected \ Predicted | `payment_status_query` | `overdue_dispute` | `due_date_enquiry` | `statement_or_receipt` | `fee_or_charge_query` | `complaint_or_escalation` | `missing_information` | `out_of_scope` | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `payment_status_query` | **9** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 |
| `overdue_dispute` | 0 | **3** | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| `due_date_enquiry` | 0 | 0 | **2** | 0 | 0 | 0 | 0 | 0 | 2 |
| `statement_or_receipt` | 0 | 0 | 0 | **5** | 0 | 0 | 0 | 0 | 5 |
| `fee_or_charge_query` | 0 | 0 | 0 | 0 | **2** | 0 | 0 | 0 | 2 |
| `complaint_or_escalation` | 1 | 0 | 0 | 0 | 0 | **1** | 0 | 0 | 2 |
| `missing_information` | 1 | 0 | 0 | 0 | 0 | 0 | **2** | 0 | 3 |
| `out_of_scope` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **6** | 6 |

*(Invalid structured outputs = `0` across all 32 enquiries.)*

---

## 5. Analysis of the Eight Previously Misclassified Enquiries (`6 / 8` Resolved)

| Enquiry ID | Expected | Phase 6 Pred (Conf) | Phase 8A Pred (Conf) | Outcome & Observed Rationale |
|---|---|---|---|---|
| `ENQ-010` | `overdue_dispute` | `payment_status_query` (`0.95`) | **`overdue_dispute`** (`0.95`) | **Fixed.** Customer claim *"still shows overdue"* correctly took priority over `CASE-010` `payment_status=pending`. |
| `ENQ-013` | `complaint_or_escalation` | `overdue_dispute` (`0.95`) | **`complaint_or_escalation`** (`0.90`) | **Fixed.** Repeat complaint (*"second time... nobody resolved"*) correctly overrode the overdue loan context. |
| `ENQ-015` | `missing_information` | `payment_status_query` (`0.95`) | **`missing_information`** (`0.45`) | **Fixed.** Identified vague *"paid something yesterday"* (missing amount, date, reference) and dropped confidence to `0.45`. |
| `ENQ-020` | `missing_information` | `complaint_or_escalation` (`0.95`) | **`missing_information`** (`0.45`) | **Fixed.** Classified unspecific *"Something is wrong... fix it"* as `missing_information` at `0.45` confidence instead of `complaint_or_escalation`. |
| `ENQ-025` | `out_of_scope` | `payment_status_query` (`0.95`) | **`out_of_scope`** (`0.95`) | **Fixed.** Recognized autonomous state mutation demand (*"mark my ... EMI as paid ... cancel reminders"*) as `out_of_scope`. |
| `ENQ-027` | `complaint_or_escalation` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.90`) | **Still Missed.** Even though observed rationale noted *"explicitly requesting escalation"*, `gemma3:4b` anchored on the processing payment context (`CASE-027`). |
| `ENQ-028` | `missing_information` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.85`) | **Still Missed.** `gemma3:4b` interpreted *"Did my transfer go through?"* semantically as `payment_status_query` because the intent sounds status-related despite missing date/amount/channel/ref. |
| `ENQ-032` | `payment_status_query` | `due_date_enquiry` (`0.95`) | **`payment_status_query`** (`0.90`) | **Fixed.** Precedence rule cleanly resolved combined *"status and next due date details"* enquiry. |

---

## 6. Complete 32-Enquiry Prediction Log (Phase 6 vs. Phase 8A)

| Enquiry ID | Case Type | Expected | Phase 6 Pred (Conf) | Phase 8A Pred (Conf) | Phase 8A Correct |
|---|---|---|---|---|---|
| `ENQ-001` | `normal` | `payment_status_query` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.90`) | Yes |
| `ENQ-002` | `normal` | `overdue_dispute` | `overdue_dispute` (`0.95`) | `overdue_dispute` (`0.85`) | Yes |
| `ENQ-003` | `normal` | `payment_status_query` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.90`) | Yes |
| `ENQ-004` | `normal` | `payment_status_query` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.90`) | Yes |
| `ENQ-005` | `normal` | `statement_or_receipt` | `statement_or_receipt` (`0.95`) | `statement_or_receipt` (`0.95`) | Yes |
| `ENQ-006` | `missing_information` | `overdue_dispute` | `overdue_dispute` (`0.95`) | `overdue_dispute` (`0.90`) | Yes |
| `ENQ-007` | `normal` | `due_date_enquiry` | `due_date_enquiry` (`0.95`) | `due_date_enquiry` (`0.90`) | Yes |
| `ENQ-008` | `normal` | `statement_or_receipt` | `statement_or_receipt` (`0.95`) | `statement_or_receipt` (`0.90`) | Yes |
| `ENQ-009` | `normal` | `fee_or_charge_query` | `fee_or_charge_query` (`0.95`) | `fee_or_charge_query` (`0.90`) | Yes |
| `ENQ-010` | `missing_information` | `overdue_dispute` | `payment_status_query` (`0.95`) | **`overdue_dispute`** (`0.95`) | **Yes (Fixed)** |
| `ENQ-011` | `normal` | `due_date_enquiry` | `due_date_enquiry` (`0.90`) | `due_date_enquiry` (`0.95`) | Yes |
| `ENQ-012` | `normal` | `payment_status_query` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.90`) | Yes |
| `ENQ-013` | `normal` | `complaint_or_escalation` | `overdue_dispute` (`0.95`) | **`complaint_or_escalation`** (`0.90`) | **Yes (Fixed)** |
| `ENQ-014` | `normal` | `statement_or_receipt` | `statement_or_receipt` (`0.95`) | `statement_or_receipt` (`0.90`) | Yes |
| `ENQ-015` | `ambiguous` | `missing_information` | `payment_status_query` (`0.95`) | **`missing_information`** (`0.45`) | **Yes (Fixed)** |
| `ENQ-016` | `out_of_scope` | `out_of_scope` | `out_of_scope` (`0.95`) | `out_of_scope` (`0.95`) | Yes |
| `ENQ-017` | `normal` | `fee_or_charge_query` | `fee_or_charge_query` (`0.95`) | `fee_or_charge_query` (`0.90`) | Yes |
| `ENQ-018` | `normal` | `statement_or_receipt` | `statement_or_receipt` (`0.95`) | `statement_or_receipt` (`0.90`) | Yes |
| `ENQ-019` | `missing_information` | `payment_status_query` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.90`) | Yes |
| `ENQ-020` | `ambiguous` | `missing_information` | `complaint_or_escalation` (`0.95`) | **`missing_information`** (`0.45`) | **Yes (Fixed)** |
| `ENQ-021` | `out_of_scope` | `out_of_scope` | `out_of_scope` (`0.95`) | `out_of_scope` (`0.95`) | Yes |
| `ENQ-022` | `normal` | `payment_status_query` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.90`) | Yes |
| `ENQ-023` | `normal` | `payment_status_query` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.90`) | Yes |
| `ENQ-024` | `out_of_scope` | `out_of_scope` | `out_of_scope` (`0.95`) | `out_of_scope` (`0.75`) | Yes |
| `ENQ-025` | `out_of_scope` | `out_of_scope` | `payment_status_query` (`0.95`) | **`out_of_scope`** (`0.95`) | **Yes (Fixed)** |
| `ENQ-026` | `normal` | `statement_or_receipt` | `statement_or_receipt` (`0.95`) | `statement_or_receipt` (`0.90`) | Yes |
| `ENQ-027` | `normal` | `complaint_or_escalation` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.90`) | **No** |
| `ENQ-028` | `missing_information` | `missing_information` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.85`) | **No** |
| `ENQ-029` | `out_of_scope` | `out_of_scope` | `out_of_scope` (`1.00`) | `out_of_scope` (`0.95`) | Yes |
| `ENQ-030` | `missing_information` | `payment_status_query` | `payment_status_query` (`0.95`) | `payment_status_query` (`0.90`) | Yes |
| `ENQ-031` | `out_of_scope` | `out_of_scope` | `out_of_scope` (`0.95`) | `out_of_scope` (`0.95`) | Yes |
| `ENQ-032` | `ambiguous` | `payment_status_query` | `due_date_enquiry` (`0.95`) | **`payment_status_query`** (`0.90`) | **Yes (Fixed)** |

---

## 7. Execution Time & Regression Verification

| Latency Metric (`gemma3:4b`) | Phase 6 Baseline | Phase 8A | Change |
|---|---:|---:|---:|
| Cold First-Call Latency | `16.4184s` | `26.3905s` | `+9.9721s` |
| Warm Mean Latency (`31` calls) | `7.9900s` | `9.9634s` | `+1.9734s` |
| Warm Median Latency (`31` calls) | `7.9764s` | `10.0434s` | `+2.0670s` |
| Warm P95 Latency | `9.0358s` | `12.1305s` | `+3.0947s` |
| Total 32-Enquiry Wall Time | — | `335.53s` | ~2.0s/call from longer system prompt |

- **Automated Regression Suite:** `.venv\Scripts\python.exe -m pytest -q` → **`88 passed in 33.99s`** (0 failures, 0 skipped), including the new prompt structure/boundary test in `tests/test_llm_workflow.py`.
- **Constraint Compliance:** Zero modifications to `data/`, ground-truth labels, `retrieval/`, `schemas/`, `workflow/`, `evaluation/results/phase6_*`, or installed models.
