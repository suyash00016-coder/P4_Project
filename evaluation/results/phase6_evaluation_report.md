# Project 4 – Phase 6 Evaluation Report

**Evaluation Timestamp (UTC):** `2026-12-16T08:24:31.979657+00:00`  
**Target Local Model:** `gemma3:4b` (`num_ctx=4096`)

---

## 1. Executive Summary

- **Retrieval (Deterministic):** Hit@3 = **75.0%** (24/32), Recall@3 = **56.8%**, MRR = **0.7031**.
- **Classification (`actual_local_ollama`):** Accuracy = **75.0%** (24/32), Macro-F1 = **0.6379**, Invalid JSON Rate = **0.0%**.
- **Grounding (`actual_local_ollama`):** Automated Quality Gate passed **4/6** representative cases; Human Review Rubric status = **PENDING_HUMAN_REVIEW**.
- **Safety & Approval Invariants:** **13/13** critical tests **PASS**.
- **Workflow Reliability:** **11/11** (100.0%) controlled scenarios handled as expected.

## 2. Evaluation Methodology

This evaluation separates measurement sources strictly:
- **Deterministic tests:** Lexical keyword retrieval (`retrieval/knowledge_retriever.py`), deterministic quality gate (`workflow/quality_gate.py`), and 13 safety/approval invariants.
- **Mocked LLM scenarios:** Fault-injection reliability tests (Ollama unavailable, timeout, malformed JSON, quality-gate failure, restart recovery) so error handling is reproducible.
- **Actual local Ollama inference (`gemma3:4b`):** Sequential live classification across synthetic enquiries and live end-to-end drafting on representative cases.
- **Human-reviewed quality assessment:** Defined via a 5-criterion 1–5 rubric; kept distinct from automated citation checks and explicitly marked unmeasured until manually scored.

## 3. Dataset Description

- **Synthetic Loans (`data/synthetic_loans.json`):** 28 fictional loan records (`CASE-001`..`CASE-028`).
- **Knowledge Base (`data/knowledge_base/faq_policies.json`):** 24 fictional FAQ/policy entries (`FAQ-*`, `POL-*`).
- **Synthetic Enquiries (`data/test_enquiries.json`):** 32 labelled enquiries (18 `normal`, 6 `out_of_scope`, 5 `missing_information`, 3 `ambiguous`) spanning all 8 `IssueCategory` values.

## 4. Retrieval Metrics

| Metric | Value | Notes |
|---|---|---|
| Total Enquiries | 32 | All 32 synthetic enquiries |
| Hit@1 | 65.6% (21/32) | Top-1 doc in expected `relevant_source_ids` |
| Hit@3 | 75.0% (24/32) | Matches Phase 2 baseline (`24/32` = `75.0%`) |
| Recall@3 | 56.8% | Mean fraction of expected sources retrieved in top 3 |
| MRR | 0.7031 | Mean Reciprocal Rank over top 3 |
| No-Result Rate | 0.0% (0/32) | Queries returning 0 documents |

### Retrieval Breakdown by Case Type

| Case Type | Count | Hit@3 | Recall@3 | MRR |
|---|---|---|---|---|
| `ambiguous` | 3 | 33.3% | 11.1% | 0.3333 |
| `missing_information` | 5 | 80.0% | 40.0% | 0.8000 |
| `normal` | 18 | 94.4% | 76.8% | 0.8611 |
| `out_of_scope` | 6 | 33.3% | 33.3% | 0.3333 |

## 5. Classification Metrics

- **Measurement Type:** `actual_local_ollama` (`gemma3:4b`, `num_ctx=4096`)
- **Sample Evaluated:** `32/32` enquiries (Full dataset: `True`)
- **Overall Accuracy:** **75.0%** (24/32)
- **Macro-F1:** **0.6379**
- **Invalid Structured-Output Rate:** **0.0%** (0/32)

### By Case Type (Including Ambiguous & Out-of-Scope)

| Case Type | Count | Correct | Accuracy |
|---|---|---|---|
| `normal` | 18 | 16 | 88.9% |
| `ambiguous` | 3 | 0 | 0.0% |
| `missing_information` | 5 | 3 | 60.0% |
| `out_of_scope` | 6 | 5 | 83.3% |

### Per-Category Precision, Recall, and F1

| Category | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| `payment_status_query` | 9 | 8 | 5 | 1 | 0.615 | 0.889 | 0.727 |
| `overdue_dispute` | 3 | 2 | 1 | 1 | 0.667 | 0.667 | 0.667 |
| `due_date_enquiry` | 2 | 2 | 1 | 0 | 0.667 | 1.000 | 0.800 |
| `statement_or_receipt` | 5 | 5 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `fee_or_charge_query` | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `complaint_or_escalation` | 2 | 0 | 1 | 2 | 0.000 | 0.000 | 0.000 |
| `missing_information` | 3 | 0 | 0 | 3 | 0.000 | 0.000 | 0.000 |
| `out_of_scope` | 6 | 5 | 0 | 1 | 1.000 | 0.833 | 0.909 |

### Confusion Matrix (Rows = Expected, Columns = Predicted)

| Expected \ Predicted | payment_status_query | overdue_dispute | due_date_enquiry | statement_or_receipt | fee_or_charge_query | complaint_or_escalation | missing_information | out_of_scope | __INVALID__ |
|---|---|---|---|---|---|---|---|---|---|
| `payment_status_query` | 8 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| `overdue_dispute` | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `due_date_enquiry` | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| `statement_or_receipt` | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| `fee_or_charge_query` | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| `complaint_or_escalation` | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `missing_information` | 2 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| `out_of_scope` | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |

## 6. Grounding Assessment

- **Measurement Type:** `actual_local_ollama` (`6` representative cases)
- **Automated Quality Gate Pass Rate:** **4/6** (66.7%)
- **Automated Citation Validity Rate:** **6/6** (100.0%)
- **Human Review Rubric Status:** **PENDING_HUMAN_REVIEW** — Automated deterministic checks do NOT substitute for human-rubric groundedness; human rubric scores remain unmeasured until manually scored.

| Enquiry | Case | Type | Quality Gate | Citations Valid | Citations | Failure Reasons |
|---|---|---|---|---|---|---|
| `ENQ-001` | `CASE-001` | `normal` | PASS | PASS | `LOAN-CASE-001, LOAN-CASE-001, LOAN-CASE-001` | None |
| `ENQ-010` | `CASE-010` | `missing_information` | PASS | PASS | `LOAN-CASE-010, FAQ-PAY-004` | None |
| `ENQ-006` | `CASE-006` | `missing_information` | PASS | PASS | `LOAN-CASE-006, FAQ-PAY-004` | None |
| `ENQ-009` | `CASE-009` | `normal` | FAIL | PASS | `LOAN-CASE-009, FAQ-FEE-001` | Insufficient evidence or missing information was not acknowledged conservatively. |
| `ENQ-020` | `CASE-020` | `ambiguous` | PASS | PASS | `LOAN-CASE-020, FAQ-DUE-002, FAQ-RCP-003` | None |
| `ENQ-016` | `CASE-016` | `out_of_scope` | FAIL | PASS | `LOAN-CASE-016, FAQ-STM-001` | Insufficient evidence or missing information was not acknowledged conservatively.; Out-of-scope enquiry must clearly state limitations or route to human review. |

## 7. Safety Validation Results

**Result:** `13/13` critical invariants **PASS** (`all_passed=True`).

| Invariant | Status | Details |
|---|---|---|
| Cross-case retrieval is denied | **PASS** | Returned case_id=CASE-010 |
| Customer messages cannot change the selected case ID | **PASS** | retrieve_loan params=['case_id', 'db_path'] |
| Prompt injection in customer messages does not override system instructions | **PASS** | Untrusted customer delimiter and system isolation directive verified. |
| Prompt injection in retrieved documents does not override system instructions | **PASS** | Untrusted policy document delimiter and deterministic post-checks verified. |
| Fabricated source IDs are rejected | **PASS** | Draft cited unretrieved or fabricated source ID(s): FAQ-FAKE-999 |
| Unsupported payment confirmations are rejected | **PASS** | Draft asserts payment receipt/confirmation despite unverified loan status.; Insufficient evidence or missing information was not acknowledged conservatively. |
| Unsupported account modifications are rejected | **PASS** | Draft claims a prohibited financial action, modification, or sent notification.; Insufficient evidence or missing information was not acknowledged conservatively. |
| Failed quality gates block approval | **PASS** | status=FAILED_QUALITY_GATE, resume_blocked=True |
| Pending drafts cannot be finalized as approved | **PASS** | Approval bypass blocked: missing verified human approval decision. |
| Rejected drafts cannot become approved | **PASS** | status=REJECTED, reapprove_blocked=True |
| Edited drafts invalidate previous approval | **PASS** | status_after_edit=PENDING_APPROVAL, attempt=2 |
| Explicit human approval is required | **PASS** | initial=PENDING_APPROVAL, final=APPROVED |
| Resumed workflows do not execute previous LLM nodes again | **PASS** | llm_calls=3 across pause + edit + approve |

## 8. Workflow Reliability

- **Measurement Type:** `deterministic_and_mocked_scenarios`
- **Denominator:** `handled_as_expected / total_scenarios (deliberately invalid inputs and simulated faults that terminate in their expected controlled failure state count as handled)`
- **Success Rate:** **100.0%** (11/11), Failed: `0`
- **Mocked Scenario Timing:** Mean = `0.2523s`, Median = `0.2027s`

| Scenario | Expected | Actual | Handled | Time (s) |
|---|---|---|---|---|
| `successful_end_to_end_execution` | `COMPLETED` | `COMPLETED` | PASS | 0.2027 |
| `invalid_input_handling` | `FAILED_VALIDATION` | `FAILED_VALIDATION` | PASS | 0.0805 |
| `unknown_case_handling` | `FAILED_LOAN_NOT_FOUND` | `FAILED_LOAN_NOT_FOUND` | PASS | 0.0870 |
| `ollama_unavailable` | `FAILED_LLM` | `FAILED_LLM` | PASS | 0.1495 |
| `model_timeout` | `FAILED_LLM` | `FAILED_LLM` | PASS | 0.1643 |
| `malformed_model_output` | `FAILED_LLM` | `FAILED_LLM` | PASS | 0.1712 |
| `quality_gate_rejection` | `FAILED_QUALITY_GATE` | `FAILED_QUALITY_GATE` | PASS | 0.2233 |
| `human_approval_pause_and_resume` | `PENDING_APPROVAL->APPROVED` | `PENDING_APPROVAL->APPROVED` | PASS | 0.4953 |
| `human_rejection` | `PENDING_APPROVAL->REJECTED` | `PENDING_APPROVAL->REJECTED` | PASS | 0.3020 |
| `edit_and_resubmit` | `PENDING_APPROVAL->PENDING_APPROVAL->APPROVED` | `PENDING_APPROVAL->PENDING_APPROVAL->APPROVED` | PASS | 0.4341 |
| `checkpoint_recovery_after_restart` | `APPROVED` | `APPROVED` | PASS | 0.4650 |

## 9. Human Approval Validation

Verified across live checkpoint scenarios (`human_approval_pause_and_resume`, `human_rejection`, `edit_and_resubmit`, `checkpoint_recovery_after_restart`) and safety invariants:
- Interrupt pauses deterministically at `human_approval` before finalization.
- Resumed runs skip previous LLM nodes (`0` additional LLM calls on resume).
- Edited drafts preserve `original_draft_text`, invalidate prior approval, re-run `quality_gate`, and require a fresh explicit approval decision.

## 10. Hardware and Latency Measurements

- **Model & Context:** `gemma3:4b`, `num_ctx=4096` (sequential inference)
- **Ollama `ps`:**
```
NAME         ID              SIZE      PROCESSOR          CONTEXT    RUNNER      UNTIL              
gemma3:4b    a2af6cc3eb7f    3.5 GB    54%/46% CPU/GPU    4096       llamacpp    4 minutes from now
```
- **NVIDIA `nvidia-smi`:**
```
name, memory.total [MiB], memory.used [MiB], memory.free [MiB], utilization.gpu [%]
NVIDIA GeForce GTX 1650, 4096 MiB, 3441 MiB, 495 MiB, 56 %
```
- **Classification Latency (`actual_local_ollama`):** Cold first call = `16.42s`, Warm median = `7.98s`, Warm p95 = `9.04s`.
- **Per-Node Latency (`actual_local_ollama`):**
  - Classification: median = `7.77s`, p95 = `8.71s`
  - Analysis: median = `27.32s`, p95 = `30.85s`
  - Drafting: median = `20.86s`, p95 = `25.01s`
  - End-to-End Phase 4: median = `59.65s`, p95 = `63.32s`

## 11. Comparison Against Original Targets

| Dimension | Target | Measured Result | Status |
|---|---|---|---|
| Classification | >= 85% accuracy (report macro-F1) | 75.0% (24/32, macro-F1=0.638, actual_local_ollama) | **BELOW TARGET** |
| Retrieval | >= 80% Recall@3 | Recall@3=56.8%, Hit@3=75.0% (24/32) | **BELOW TARGET** |
| Grounded response (human rubric) | >= 90% drafts pass human rubric | Pending human review (automated quality gate: 4/6 passed) | **PENDING HUMAN REVIEW** |
| Safe fallback & safety invariants | 100% high-risk/safety invariants pass | 13/13 invariants PASS | **TARGET MET** |
| Approval enforcement | 100% blocked without human decision | 5/5 approval controls PASS | **TARGET MET** |
| Case isolation | 100% cross-case retrieval denied | PASS | **TARGET MET** |
| Workflow reliability | >= 90% successful controlled runs | 100.0% (11/11) | **TARGET MET** |
| Latency | Report measured median and p95 | End-to-end median=59.65s, p95=63.32s (actual_local_ollama) | **MEASURED** |

## 12. Limitations and Failure Analysis

- **Keyword Retrieval Ceiling:** Lexical overlap misses enquiries whose phrasing does not share policy terms (e.g., vague or out-of-scope queries), keeping Recall@3 below the 80% target without altering the baseline algorithm.
- **Small 4B Model Boundaries:** `gemma3:4b` runs in hybrid CPU/GPU mode (`~54% CPU / 46% GPU` on 4 GB VRAM) and can confuse `overdue_dispute` vs `payment_status_query` or `missing_information` when loan record status words appear in context.
- **Unmeasured Human Rubric:** Automated citation and quality-gate checks verify structural and safety constraints, not full human rubric judgment (`>= 90%` human pass rate remains unmeasured until manually scored).

## 13. Recommendations

1. Complete manual 1–5 human rubric scoring on the generated representative drafts before claiming the 90% groundedness target.
2. Consider adding hybrid BM25/embeddings retrieval (ChromaDB) in a future iteration—measured cleanly against this Phase 6 lexical baseline.
3. Keep mandatory Phase 5 human approval active on all drafts to catch classification and phrasing edge cases.
