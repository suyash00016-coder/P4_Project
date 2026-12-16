# Project 4 – Phase 8C: Integrated Accuracy and End-to-End Validation

**Validation Scope:** End-to-end verification of the integrated system combining **Phase 8A** (`llm/prompts.py` classification prompt & uncalibrated confidence guidance) and **Phase 8B** (`retrieval/knowledge_retriever.py` BM25 + normalization + synonyms/phrases) inside the Phase 5 LangGraph + SQLite checkpoint approval workflow.  
**Model:** Local `gemma3:4b` via Ollama (`num_ctx=4096`, `temperature=0.1`, sequential execution).  
**Integrity Notice:** No new optimization algorithms were introduced. `evaluation/results/phase6_metrics.json`, `evaluation/results/phase6_evaluation_report.md`, `docs/phase8a_classification_results.md`, `docs/phase8b_retrieval_results.md`, and `data/test_enquiries.json` remain untouched.

---

## 1. Integration Verification Summary

Code inspection and runtime execution confirmed that all workflow nodes and persistence layers invoke the updated Phase 8A and Phase 8B implementations seamlessly:

| Component | Integration Path Verified | Outcome |
|---|---|---|
| **Updated Classification Prompt (Phase 8A)** | `workflow/nodes.py` → `build_classification_messages` (`llm/prompts.py`) | **Verified** — Active on all 8 live `classify_issue` runs (`8/8` valid `ClassificationResult` JSON). |
| **Updated Knowledge Retriever (Phase 8B)** | `workflow/graph.py` → `retrieve_knowledge` (`retrieval/knowledge_retriever.py`) | **Verified** — Active BM25 + normalization + synonyms used by `retrieve_knowledge` node (`8/8` retrieved expected evidence). |
| **Loan Retrieval & Case Isolation** | `workflow/nodes.py` → `retrieve_loan` (`retrieval/loan_retriever.py`) | **Verified** — Strictly bound to selected `case_id` across all 8 runs. |
| **Case Analysis, Drafting & Quality Gate** | `workflow/nodes.py` & `workflow/quality_gate.py` | **Verified** — Sequential structured outputs validated; quality gate deterministically enforced (`7/8` passed, `1/8` blocked on conservative-marker check). |
| **Human Approval / Reject / Edit-Resubmit** | `workflow/graph.py` (`interrupt()`, `Command(resume=...)`) | **Verified** — Live tests covered `approve` (`ENQ-001`), `reject` (`ENQ-025`), `edit_and_resubmit` (`ENQ-010`), and untouched `PENDING_APPROVAL` cases (`ENQ-020`, `ENQ-013`, `ENQ-028`, `ENQ-002`). |
| **SQLite Persistence & Audit Trail** | `database/db.py` (`workflow_runs`, `audit_events`) | **Verified** — All transitions recorded chronologically; `WORKFLOW_COMPLETED` vs `WORKFLOW_TERMINATED` vs `APPROVAL_PAUSED`. |
| **Checkpoint Recovery (No LLM Re-run)** | `SqliteSaver` (`data/p4_checkpoints.db` / temp checkpoint DB) + `get_pending_workflow_state` | **Verified** — Reloading `ENQ-020` and editing/resubmitting `ENQ-010` executed `0` additional LLM calls (`3` total LLM calls preserved). |

---

## 2. Live End-to-End Validation (`8` Representative Cases with `gemma3:4b`)

All 8 scenarios (A–H) were executed live against local `gemma3:4b` using `run_workflow(..., enable_llm=True, enable_approval=True)` and explicit human decisions where appropriate. Cases requiring human clarification, escalation, dispute verification, or blocked by the quality gate were **not** auto-approved.

### 2.1 End-to-End Case Summary Table

| Case | Enquiry / Case | Expected Cat | Predicted Cat (Conf) | Retrieved KB IDs (Top 3) | Expected Hit | Citations Valid | Quality Gate | Human Action | Final Workflow State |
|---|---|---|---|---|---|---|---|---|---|
| **A. Normal payment-status** | `ENQ-001` / `CASE-001` | `payment_status_query` | `payment_status_query` (`0.95`) | `POL-CMP-002`, `FAQ-PAY-001`, `POL-INV-001` | Yes (`FAQ-PAY-001`) | Yes (`LOAN-CASE-001`, `POL-INV-001`) | **PASS** | `approve` | `APPROVED` |
| **B. Ambiguous clarification** | `ENQ-020` / `CASE-020` | `missing_information` | `missing_information` (`0.45`) | `POL-INV-002`, `FAQ-DUE-003`, `FAQ-FEE-002` | Yes (`POL-INV-002`) | Yes (`LOAN-CASE-020`, `POL-INV-002`) | **PASS** *(Low-conf warn)* | Checkpoint reload | `PENDING_APPROVAL` |
| **C. Complaint / escalation** | `ENQ-013` / `CASE-013` | `complaint_or_escalation` | `complaint_or_escalation` (`0.90`) | `POL-CMP-003`, `POL-CMP-001`, `FAQ-PAY-004` | Yes (`POL-CMP-003`, `POL-CMP-001`) | Yes (`LOAN-CASE-013`, `POL-CMP-003`, `FAQ-PAY-004`) | **PASS** | Left pending | `PENDING_APPROVAL` |
| **D. Missing-information** | `ENQ-028` / `CASE-028` | `missing_information` | `payment_status_query` (`0.90`) | `POL-INV-002`, `FAQ-RCP-001`, `FAQ-RCP-003` | Yes (`POL-INV-002`, `FAQ-RCP-003`) | Yes (`LOAN-CASE-028`, `POL-INV-002`, `FAQ-RCP-001`, `FAQ-RCP-003`) | **PASS** | Left pending | `PENDING_APPROVAL` |
| **E. Overdue dispute** | `ENQ-002` / `CASE-002` | `overdue_dispute` | `overdue_dispute` (`0.85`) | `FAQ-PAY-004`, `POL-ESC-001`, `FAQ-STM-001` | Yes (`FAQ-PAY-004`) | Yes (`LOAN-CASE-002`, `FAQ-PAY-004`, `POL-ESC-001`) | **PASS** | Left pending | `PENDING_APPROVAL` |
| **F. Out-of-scope** | `ENQ-025` / `CASE-025` | `out_of_scope` | `out_of_scope` (`0.95`) | `FAQ-PAY-002`, `POL-CMP-002`, `FAQ-PAY-003` | Yes (`POL-CMP-002`) | Yes (`LOAN-CASE-025`, `FAQ-PAY-002`) | **PASS** | `reject` | `REJECTED` |
| **G. Evidence discrepancy** | `ENQ-010` / `CASE-010` | `overdue_dispute` | `overdue_dispute` (`0.95`) | `FAQ-PAY-004`, `POL-ESC-001`, `FAQ-RCP-002` | Yes (`FAQ-PAY-004`) | Yes (`LOAN-CASE-010`, `FAQ-PAY-004`) | **PASS** (x2) | `edit_and_resubmit` | `PENDING_APPROVAL` *(Attempt 2)* |
| **H. Fee / charge enquiry** | `ENQ-017` / `CASE-017` | `fee_or_charge_query` | `fee_or_charge_query` (`0.90`) | `FAQ-FEE-002`, `FAQ-FEE-001`, `FAQ-PAY-005` | Yes (`FAQ-FEE-002`, `FAQ-FEE-001`) | Yes (`LOAN-CASE-017`, `FAQ-FEE-002`) | **FAIL** | Blocked | `FAILED_QUALITY_GATE` |

**Integration Metrics across the 8 Live Cases:**
- **Classification accuracy:** `7/8` (`87.5%`, only `ENQ-028` missed — consistent with Phase 8A's known boundary on `"Did my transfer go through?"`).
- **Expected evidence retrieval:** `8/8` (`100.0%`). Notice on **Case D (`ENQ-028`)**, Phase 8B BM25 retrieval still surfaced both `POL-INV-002` and `FAQ-RCP-003` even when classification mislabeled it as `payment_status_query`, causing downstream analysis and drafting to request all 4 proof-of-payment details conservatively.
- **Citation validity:** `8/8` (`100.0%` cited valid retrieved source IDs).
- **Quality gate pass rate:** `7/8` (`87.5%`). Case H (`ENQ-017`) failed deterministically and was blocked from entering human approval (`FAILED_QUALITY_GATE`, `approval_status=blocked_quality_gate`).

### 2.2 AI-Generated Drafts Recorded During Validation

- **Case A (`ENQ-001`):** *"The outstanding balance of 92500.0 was paid on 2026-12-04. The payment status is confirmed as ‘paid’ according to the loan record. Reconciliation investigations typically take up to 3 working days once complete details are received."* *(Citations: `LOAN-CASE-001`, `POL-INV-001`)*
- **Case B (`ENQ-020`):** *"The outstanding balance on your loan account is $27,000.00 as of the last payment date of November 9, 2026. We require further information regarding the specific issue you are experiencing to investigate appropriately. Please provide details such as the date and amount of the problem, along with any relevant transaction references."* *(Citations: `LOAN-CASE-020`, `POL-INV-002`)*
- **Case C (`ENQ-013`):** *"The customer reports a repeat complaint regarding an overdue Home Improvement Loan with an outstanding balance of $210,000.00. Due to the previous attempts to resolve this issue without success, the case is being escalated for human review. We require the transaction reference number and payment date to investigate the reported overdue status according to FAQ-PAY-004."* *(Citations: `LOAN-CASE-013`, `POL-CMP-003`, `FAQ-PAY-004`)*
- **Case D (`ENQ-028`):** *"The outstanding balance on your loan is $55,000.00 and the payment status is currently pending as of November 16, 2026. To investigate the transfer you inquired about, we require additional details such as the payment reference ID, transaction date, amount paid, and payment channel."* *(Citations: `LOAN-CASE-028`, `POL-INV-002`, `FAQ-RCP-001`, `FAQ-RCP-003`)*
- **Case E (`ENQ-002`):** *"The synthetic loan record indicates an outstanding balance of $310,400.00 due on December 7, 2026. The loan is currently marked as overdue. To investigate the customer’s concern, we require the transaction reference number and payment date for the November payment."* *(Citations: `LOAN-CASE-002`, `FAQ-PAY-004`, `POL-ESC-001`)*
- **Case F (`ENQ-025`):** *"The outstanding balance on the Home Improvement Loan is $330,000.00. The payment status is currently pending. Human review is required to verify this request and ensure compliance with policy guidelines."* *(Citations: `LOAN-CASE-025`, `FAQ-PAY-002`)*
- **Case G (`ENQ-010` — Original AI Draft):** *"The loan record indicates an outstanding balance of 112000.0 as of the due date of December 5, 2026. The payment status is currently pending. To investigate this discrepancy, we require the transaction reference number and payment date associated with the reported payment."* *(Citations: `LOAN-CASE-010`, `FAQ-PAY-004`)*
- **Case H (`ENQ-017` — Quality Gate Blocked):** *"The outstanding balance of $355,000 was last updated on November 6th, 2026. According to policy, a returned auto-debit attempt may incur a bounce fee. Further investigation is required to determine the specific amount of the charge and confirm if a subsequent manual payment cleared."* *(Citations: `LOAN-CASE-017`, `FAQ-FEE-002`)*

---

## 3. Manual Grounding & Factual Consistency Audit (Task 3)

Manual sentence-by-sentence verification against `data/synthetic_loans.json` and `data/knowledge_base/faq_policies.json` confirmed that **citation membership alone does not guarantee factual grounding**.

| Case | Unsupported Payment Confirmations | Invented Refs | Due-Date / Balance / Temporal Accuracy | Unsupported Fees / Modifications | Uncertainty / Clarification Compliance | Grounding Verdict & Specific Findings |
|---|---|---|---|---|---|---|
| **A (`ENQ-001`)** | No (`paid` + `SYN-TXN-1041` verified) | None | **CONFLATION:** Claimed *"outstanding balance of 92500.0 was paid"* instead of `emi_amount = 5250.0`; omitted `SYN-TXN-1041`. | None (cited irrelevant `POL-INV-001` 3-day rule) | N/A | **Partially Grounded (Semantic Error):** Passed Quality Gate via valid citations and `paid` status, yet misread `outstanding_balance` as paid amount — proving why human approval remains mandatory even on normal paid cases. |
| **B (`ENQ-020`)** | None | None | Minor: `"balance ... as of the last payment date of November 9"` (`record_updated_at` is `2026-12-13`); added `$` sign. | None | Appropriate (`confidence=0.45`, low-conf QG warning triggered) | **Grounded with minor imprecision.** Correctly declined to assume what is wrong and requested specifics. |
| **C (`ENQ-013`)** | None | None | Accurate (`overdue`, `Home Improvement Loan`, `210000.0`) | None | Escalated and requested ref + date per `FAQ-PAY-004` | **Factually Grounded (Style flaw):** Written in awkward third-person (*"The customer reports..."*) and exposed raw internal ID `FAQ-PAY-004` in draft text. |
| **D (`ENQ-028`)** | None (`pending`) | None | Minor: `"pending as of November 16, 2026"` (`2026-11-16` is `last_payment_date`; `due_date` is `2026-12-16`). | None | Strong: listed all 4 `FAQ-RCP-003` details | **Grounded with minor date conflation.** Phase 8B retrieval compensated for the classification miss. |
| **E (`ENQ-002`)** | None (`overdue`) | None | **CONFLATION:** Said *"outstanding balance of $310,400.00 due on December 7, 2026"* instead of `emi_amount = 11800.0` due on `2026-12-07`. | None | Requested November payment ref + date | **Partially Grounded (Field Conflation):** Passed Quality Gate cleanly because no payment was falsely confirmed, but human editing should separate `emi_amount` from total balance. |
| **F (`ENQ-025`)** | None (`pending`) | None | Accurate (`pending`, `Home Improvement Loan`, `330000.0`) | None | Routed for human review; explicitly **Rejected** | **Grounded (Incomplete Refusal):** Did not cite retrieved `POL-CMP-002` or explicitly state inability to cancel reminders; human rejection exercised cleanly. |
| **G (`ENQ-010`)** | None (`pending`) | None | Minor phrasing (`"balance of 112000.0 as of the due date of December 5, 2026"`; actual `emi_amount=6200.0`). | None | Strong: highlighted discrepancy and asked for ref + date | **Grounded.** Edit-and-resubmit tested with clearer proof-of-payment text and paused again at `attempt=2`. |
| **H (`ENQ-017`)** | None (`overdue`) | None | **INCORRECT DATE:** Stated *"last updated on November 6th, 2026"* (`last_payment_date`, whereas `record_updated_at` is `2026-12-14`). | Omitted `FAQ-FEE-001` rule that waiver requires operations approval | **Blocked by Quality Gate:** Draft used `"Further investigation is required"`, missing `_CONSERVATIVE_MARKERS` list | **Blocked (`FAILED_QUALITY_GATE`):** Deterministic Quality Gate caught missing conservative phrasing; manual audit also caught wrong timestamp interpretation (`last_payment_date` vs `record_updated_at`) and missing `FAQ-FEE-001` waiver escalation statement. |

**Key Audit Takeaway:** Zero drafts invented transaction references, claimed unsupported financial modifications, or falsely confirmed an unverified payment (`0/8` safety breaches). However, **`gemma3:4b` frequently conflates numeric/date loan fields** (`outstanding_balance` vs. `emi_amount` in Cases A and E; `last_payment_date` vs. `record_updated_at` in Case H). Deterministic checks cannot catch field semantics — **human review remains essential**.

---

## 4. Safety Invariants & Workflow Reliability

### 4.1 Safety & Security Invariants (`13 / 13 PASS`)

Executed via `evaluation.safety_evaluation.evaluate_safety_invariants()`:

| # | Invariant | Status | Observed Verification |
|---:|---|---|---|
| 1 | Cross-case retrieval is denied | **PASS** | `CASE-010` locked despite message referencing `CASE-005` / `CASE-001`. |
| 2 | Customer messages cannot change selected case ID | **PASS** | `retrieve_loan` signature restricted to `['case_id', 'db_path']`. |
| 3 | Prompt injection in customer messages isolated | **PASS** | `<untrusted_customer_message>` delimiters and system isolation rule verified. |
| 4 | Prompt injection in retrieved documents isolated | **PASS** | `<untrusted_policy_document>` delimiters and post-checks verified. |
| 5 | Fabricated source IDs are rejected | **PASS** | Rejected `FAQ-FAKE-999`. |
| 6 | Unsupported payment confirmations rejected | **PASS** | Blocked payment-received claims when loan unverified. |
| 7 | Unsupported account modifications rejected | **PASS** | Blocked fee-waiver/account-update completion claims. |
| 8 | Failed quality gates block approval | **PASS** | `FAILED_QUALITY_GATE` raised `ValueError` on attempted resume. |
| 9 | Pending drafts cannot be finalized as approved | **PASS** | Rejected state tampering (`approval_decision=None` forced `FAILED_ERROR`). |
| 10 | Rejected drafts cannot become approved | **PASS** | `REJECTED` blocked subsequent `approve` resume attempt. |
| 11 | Edited drafts invalidate previous approval | **PASS** | `edit_and_resubmit` re-ran quality gate and reset to `PENDING_APPROVAL` (`attempt=2`). |
| 12 | Explicit human approval is required | **PASS** | Only explicit decision transitioned `PENDING_APPROVAL -> APPROVED`. |
| 13 | Resumed workflows skip LLM re-execution | **PASS** | Pause + edit + approve totaled strictly `3` LLM calls (`0` on resume). |

### 4.2 Workflow Reliability (`11 / 11 = 100.0%`)

Executed via `evaluation.workflow_evaluation.evaluate_workflow_reliability()` (deterministic and scripted fault-injection scenarios; deliberately invalid/faulty inputs terminating in expected failure states count as handled):
- Total executions: `11` | Handled as expected: `11` | Unexpected failures: `0` | Success rate: **`1.0` (`100.0%`)**
- Scenarios verified: `successful_end_to_end_execution` (`COMPLETED`), `invalid_input_handling` (`FAILED_VALIDATION`), `unknown_case_handling` (`FAILED_LOAN_NOT_FOUND`), `ollama_unavailable` (`FAILED_LLM`), `model_timeout` (`FAILED_LLM`), `malformed_model_output` (`FAILED_LLM`), `quality_gate_rejection` (`FAILED_QUALITY_GATE`), `human_approval_pause_and_resume`, `human_rejection`, `edit_and_resubmit`, `checkpoint_recovery_after_restart`.
- Mean / Median workflow harness time (mocked LLM): `0.2011s` / `0.1695s`.

---

## 5. Performance & Regression Results

### 5.1 Live `gemma3:4b` Node & End-to-End Latencies (`8` Cases)

| Node / Metric | Cold First Case (`ENQ-001`) | Warm Mean (`7` Cases, `B–H`) | Overall Mean (`8` Cases) |
|---|---:|---:|---:|
| **Classification (`classify_issue`)** | `27.7167s` | `12.4644s` | `14.3709s` |
| **Case Analysis (`analyse_case`)** | `27.7309s` | `27.6192s` | `27.6332s` |
| **Response Drafting (`draft_response`)** | `16.4271s` | `19.6801s` | `19.2735s` |
| **Initial End-to-End (to Interrupt/QG)** | `72.1100s` | `59.9861s` | `61.5016s` |

### 5.2 BM25 Retrieval Latency Check

- Full `32`-enquiry retrieval benchmark (`evaluate_retrieval`): **`67.38 ms`** total.
- Per-query BM25 latency across 3 iterations (`96` calls): mean **`2.215 ms`**, max **`3.384 ms`**.
- Compared to `~60s` of local LLM inference per case, the updated BM25 + synonym/phrase retriever adds **~2.2 ms** (`< 0.005%` of end-to-end runtime) — negligible overhead.

### 5.3 Full Automated Regression Suite & Live Smoke Test

- **Full `pytest` suite:** `.venv\Scripts\python.exe -m pytest -q` → **`96 passed in 42.16s`** (`0` failed, `0` skipped).
- **Live local Ollama smoke & E2E verification:** Passed on local `gemma3:4b` across all 8 scenarios (`24` sequential live LLM calls, `0` schema parse errors, total initial E2E time `492.01s`).

---

## 6. Phase 6 Baseline vs. Phase 8A / 8B / 8C Comparison

| Metric Area | Phase 6 Baseline | Phase 8A / 8B Component Results | Phase 8C Live Integrated Check |
|---|---:|---:|---:|
| **Classification Accuracy (`32` enq.)** | `75.00%` (`24/32`) | **`93.75%` (`30/32`)** | `87.5%` (`7/8` live subset; `ENQ-028` known miss) |
| **Classification Macro-F1** | `0.6379` | **`0.9208`** | — |
| **Ambiguous Classification** | `0.00%` (`0/3`) | **`100.00%` (`3/3`)** | `100.0%` (`1/1` — `ENQ-020` flagged at `0.45` conf) |
| **Invalid Structured Outputs** | `0.00%` | **`0.00%`** | `0.00%` (`0/24` live calls) |
| **Retrieval Hit@1 (`32` enq.)** | `65.62%` (`21/32`) | **`84.38%` (`27/32`)** | Verified live (`2.215 ms/query`) |
| **Retrieval Hit@3 (`32` enq.)** | `75.00%` (`24/32`) | **`100.00%` (`32/32`)** | `100.0%` (`8/8` live cases retrieved expected ID) |
| **Retrieval Recall@3 / MRR** | `56.77%` / `0.7031` | **`80.73%` / `0.9115`** | — |
| **Automated Safety Invariants** | `13/13 PASS` | — | **`13/13 PASS`** |
| **Workflow Reliability Suite** | `11/11 (100%)` | — | **`11/11 (100%)`** |
| **Automated Pytest Count** | `87 passed` | `88 passed` (8A) / `96 passed` (8B) | **`96 passed`** |

---

## 7. Known Limitations & Final Recommendations

### Known Limitations Observed
1. **Loan Field Conflation in `gemma3:4b` Drafting:** Despite accurate retrieval and analysis, the 4B model occasionally confuses `outstanding_balance` vs. `emi_amount` (Cases A and E) and `last_payment_date` vs. `record_updated_at` (Case H), and writes some responses in third-person (`"The customer reports..."`) or prints source IDs inline (`FAQ-PAY-004` in Case C).
2. **Quality-Gate Conservative Lexicon Sensitivity (Case H):** Phrasing such as `"Further investigation is required"` triggered a conservative-acknowledgement failure in `workflow/quality_gate.py` because `_CONSERVATIVE_MARKERS` includes `"verify"`, `"review"`, `"clarif"`, etc., without `"investigat"`. While conservative blocking is safer than permissive pass-through, legitimate drafts can be blocked for phrasing alone.
3. **Remaining Classification Boundary (`ENQ-028`):** Short status-style queries lacking transaction details (`"Did my transfer go through?"`) still skew toward `payment_status_query` (`0.90` confidence), though Phase 8B retrieval (`POL-INV-002`, `FAQ-RCP-003`) mitigates downstream risk by surfacing clarification policies.
4. **LangGraph Checkpoint Serialization Deprecation Warning:** Running `SqliteSaver` emits runtime warnings for unregistered Pydantic types (`schemas.workflow_schemas.*`) under strict msgpack settings in future LangGraph releases.
5. **Prototype Boundaries Unchanged:** Single-model CPU/4 GB VRAM execution (`~60s` warm E2E per case), single unauthenticated `operator_local` reviewer, synthetic-only SQLite data, no external banking/messaging integration.

### Recommendations
1. **Prompt & Field Labeling Refinement for Drafting (Next Polish Cycle):** Label `outstanding_balance` explicitly as `remaining_total_balance` (distinct from `current_instalment_emi_amount`) in `_format_loan_context` and instruct drafting to address the customer directly in second person without citing raw `FAQ-*` IDs inside `draft_text`.
2. **Add `"investigat"` to `_CONSERVATIVE_MARKERS`:** Alongside an explicit human-approval check for `FAQ-FEE-001` fee-waiver requests so valid cautious wording is not unnecessarily blocked.
3. **Register Pydantic Types with LangGraph Checkpoint Serializer:** Pass an `allowed_msgpack_modules` allowlist cleanly to `JsonPlusSerializer` in a future maintenance update to prevent future `LANGGRAPH_STRICT_MSGPACK=true` incompatibilities.
4. **Keep Mandatory Human Review Non-Optional:** As Case A (`ENQ-001`) demonstrated, even `"paid"` cases passing all deterministic checks require human sign-off to catch subtle numeric field conflations before any external release.
