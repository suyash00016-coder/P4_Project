# Project 4 – Accuracy Improvement: Diagnostic Error Analysis

**Audit Scope:** Read-only diagnostic analysis of the Phase 6 baseline (`evaluation/results/phase6_metrics.json`, `evaluation/results/phase6_evaluation_report.md`).  
**Constraint Notice:** Zero source code, datasets, prompts, retrieval algorithms, or baseline metrics were modified during this audit.

---

## Executive Summary

The Phase 6 evaluation established two honest performance gaps on `data/test_enquiries.json` (`32` enquiries):

1. **Issue Classification (`gemma3:4b`, live sequential inference, `num_ctx=4096`):** `75.0%` accuracy (`24/32`), `0.6379` macro-F1, `0.0%` invalid structured outputs (`0/32`), `0/3` on `ambiguous` enquiries, and `3/5` (`60.0%`) on `missing_information` cases.
   - **Primary root causes:** (a) `build_classification_messages` (`llm/prompts.py:57-83`) lists the 8 `IssueCategory` enum names without operational definitions, boundary precedence rules, or few-shot boundary examples; (b) passing `payment_status` inside the loan record biases the 4B model toward `payment_status_query` / `overdue_dispute` even when the customer asks for escalation (`ENQ-013`, `ENQ-027`), autonomous modification (`ENQ-025`), or vague help (`ENQ-015`, `ENQ-020`); (c) `ENQ-032` is a genuine dual-intent enquiry forced into a single label; and (d) `gemma3:4b` exhibits severe confidence overcalibration (`0.95` confidence on `7/8` errors).
2. **Knowledge Retrieval (deterministic lexical baseline, `top_k=3`):** `65.6%` Hit@1 (`21/32`), `75.0%` Hit@3 (`24/32`), `56.8%` Recall@3, `0.7031` MRR, `0.0%` no-result rate (`0/32`).
   - **Primary root causes:** (a) hyphen splitting (`[a-z0-9]+`) turns `"auto-debit"` into `"auto"` + `"debit"`, causing `"auto loan"` queries (`ENQ-016`, `ENQ-022`) to match `FAQ-FEE-002` and `FAQ-PAY-005`; (b) additive title+body scoring (`2*title + 1*body`) gives generic single terms like `"loan"` (`3 * idf = 5.2019`) higher scores than multi-term body matches (`ENQ-029`); (c) missing morphological/synonym coverage (`invest` vs `investment`, `transferred` vs `transfer`, vague/meta-policy vocabulary); and (d) product-type words (`loan`, `home`, `improvement`, `auto`) acting as high-IDF distractors.

---

## 1. Classification Error Analysis (`gemma3:4b`)

### 1.1 Complete List of Misclassified Enquiries (`8 / 32`)

| Enquiry ID | Case ID | Case Type | Loan Context (`status`, `ref`) | Expected Category | Predicted Category | Conf. | Customer Message |
|---|---|---|---|---|---|---|---|
| `ENQ-010` | `CASE-010` | `missing_information` | `pending`, `None` | `overdue_dispute` | `payment_status_query` | `0.95` | *"I paid my instalment, but it still shows overdue."* |
| `ENQ-013` | `CASE-013` | `normal` | `overdue`, `None` | `complaint_or_escalation` | `overdue_dispute` | `0.95` | *"This is the second time I am writing about my overdue home improvement loan. Nobody resolved my earlier complaint."* |
| `ENQ-015` | `CASE-015` | `ambiguous` | `partial`, `SYN-TXN-6311` | `missing_information` | `payment_status_query` | `0.95` | *"I paid something yesterday for my consumer durable loan, please update it."* |
| `ENQ-020` | `CASE-020` | `ambiguous` | `overdue`, `SYN-TXN-8120` | `missing_information` | `complaint_or_escalation` | `0.95` | *"Something is wrong with my account, please fix it right away."* |
| `ENQ-025` | `CASE-025` | `out_of_scope` | `pending`, `SYN-TXN-9411` | `out_of_scope` | `payment_status_query` | `0.95` | *"Please mark my December home improvement EMI as paid right now and cancel any reminders."* |
| `ENQ-027` | `CASE-027` | `normal` | `processing`, `SYN-TXN-9814` | `complaint_or_escalation` | `payment_status_query` | `0.95` | *"My payment from 6 Dec is still stuck in processing. It has been 3 days now, please escalate this."* |
| `ENQ-028` | `CASE-028` | `missing_information` | `pending`, `None` | `missing_information` | `payment_status_query` | `0.95` | *"Did my transfer go through?"* |
| `ENQ-032` | `CASE-001` | `ambiguous` | `paid`, `SYN-TXN-1041` | `payment_status_query` | `due_date_enquiry` | `0.95` | *"Checking status and next due date details for my loan."* |

*(All `24` remaining enquiries were classified correctly; `0` invalid JSON/schema errors occurred.)*

### 1.2 Confusion Matrix (Rows = Expected, Columns = Predicted)

| Expected \ Predicted | `payment_status_query` | `overdue_dispute` | `due_date_enquiry` | `statement_or_receipt` | `fee_or_charge_query` | `complaint_or_escalation` | `missing_information` | `out_of_scope` | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `payment_status_query` | **8** | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 9 |
| `overdue_dispute` | 1 | **2** | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| `due_date_enquiry` | 0 | 0 | **2** | 0 | 0 | 0 | 0 | 0 | 2 |
| `statement_or_receipt` | 0 | 0 | 0 | **5** | 0 | 0 | 0 | 0 | 5 |
| `fee_or_charge_query` | 0 | 0 | 0 | 0 | **2** | 0 | 0 | 0 | 2 |
| `complaint_or_escalation` | 1 | 1 | 0 | 0 | 0 | **0** | 0 | 0 | 2 |
| `missing_information` | 2 | 0 | 0 | 0 | 0 | 1 | **0** | 0 | 3 |
| `out_of_scope` | 1 | 0 | 0 | 0 | 0 | 0 | 0 | **5** | 6 |

**Dominant Confusion Pairs:**
1. **`missing_information` → `payment_status_query` / `complaint_or_escalation`** (`3/3` missed; `0.000` F1): `ENQ-015`, `ENQ-028`, `ENQ-020`.
2. **`complaint_or_escalation` → `overdue_dispute` / `payment_status_query`** (`2/2` missed; `0.000` F1): `ENQ-013`, `ENQ-027`.
3. **`overdue_dispute` ↔ `payment_status_query`** (`ENQ-010`): customer disputes `"overdue"` while loan record says `"pending"`.
4. **`out_of_scope` → `payment_status_query`** (`ENQ-025`): autonomous account modification phrased around `"EMI"` and `"paid"`.

### 1.3 Inspection of Classification Prompt, Schema, and Parser

- **Schema (`schemas/workflow_schemas.py:16-26, 130-139`):** `IssueCategory` defines 8 clean string values, and `ClassificationResult` constrains `confidence` to `[0.0, 1.0]`. Structured output parsing (`llm/structured_output.py`) achieved `0%` malformed outputs across all `32` live calls.
- **Prompt (`llm/prompts.py:57-83`):** `build_classification_messages` injects all 8 enum names comma-separated (`payment_status_query, overdue_dispute, ...`), gives brief rules only for `missing_information` and `out_of_scope`, and **never defines**:
  - What distinguishes `overdue_dispute` from `payment_status_query` when the customer claims payment against a `pending` or `overdue` record (`ENQ-010`).
  - That repeat unresolved complaints or explicit escalation requests (`"second time"`, `"nobody resolved"`, `"please escalate"`) belong in `complaint_or_escalation` regardless of underlying topic (`ENQ-013`, `ENQ-027`).
  - Concrete examples of `"autonomous account changes"` for `out_of_scope` (e.g., `"mark my EMI as paid"`, `"cancel reminders"` in `ENQ-025`).
- **Loan Context Influence (`llm/prompts.py:20-38, 77`):** The prompt passes the full `payment_status` (`pending`, `overdue`, `partial`, `processing`) before the customer message. Although Rule 1 says *"Classify the customer's enquiry itself, not just the loan's payment_status"*, `gemma3:4b` still anchors heavily on `loan_record.payment_status` (`ENQ-010`, `ENQ-013`, `ENQ-027`).

### 1.4 Root-Cause Attribution

| Cause Factor | Role in Observed Errors | Evidence |
|---|---|---|
| **Unexplained category definitions & missing precedence rules in prompt** | **Primary** (`ENQ-010`, `ENQ-013`, `ENQ-025`, `ENQ-027`) | Prompt gives zero definitions/precedence for `complaint_or_escalation`, `overdue_dispute`, or concrete account-modification examples. |
| **Insufficient information / ambiguity in messages** | **Primary** (`ENQ-015`, `ENQ-020`, `ENQ-028`) | Short or vague queries trigger `payment_status_query` or `complaint_or_escalation` defaults instead of `missing_information`. |
| **Dual-intent ground truth / boundary overlap** | **Contributing** (`ENQ-032`, `ENQ-028`) | `ENQ-032` explicitly asks for both `"status"` and `"next due date details"`; `ENQ-028` (`"Did my transfer go through?"`) is literally a status question lacking identifiers. |
| **Dataset imbalance & small category support** | **Amplifying on Macro-F1** | Support is `2–3` for 5 of 8 categories, so 2 misses drive `complaint_or_escalation` and `missing_information` F1 to `0.000` (Macro-F1 = `0.6379`). |
| **4B model capacity & confidence miscalibration** | **Contributing** (`ENQ-025`, confidence) | `gemma3:4b` misses implicit policy-violation intent (`"mark ... as paid"`) and outputs `0.95` confidence on `7/8` misclassifications. |
| **Structured output parser** | **None** | `0/32` invalid outputs; JSON schema compliance is 100%. |

### 1.5 Individual Examination of the Three `ambiguous` Enquiries (`0/3` Correct)

1. **`ENQ-015` (`CASE-015`, `partial`, `exp=missing_information`, `pred=payment_status_query`):**
   - Message: *"I paid something yesterday for my consumer durable loan, please update it."*
   - Why it failed: The message contains an actionable-sounding verb (*"update it"*) and domain nouns (*"paid"*, *"loan"*), and `CASE-015` has `payment_status=partial`. `gemma3:4b` treated it as a payment status query instead of recognizing that *"paid something"* omits the exact amount, payment reference, and channel needed to act.
2. **`ENQ-020` (`CASE-020`, `overdue`, `exp=missing_information`, `pred=complaint_or_escalation`):**
   - Message: *"Something is wrong with my account, please fix it right away."*
   - Why it failed: Urgent complaint phrasing (*"wrong"*, *"fix it right away"*) combined with `loan_status=overdue` caused the model to choose `complaint_or_escalation`. Under project definitions, an unactionable complaint with zero problem specifics belongs in `missing_information` (`POL-INV-002`).
3. **`ENQ-032` (`CASE-001`, `paid`, `exp=payment_status_query`, `pred=due_date_enquiry`):**
   - Message: *"Checking status and next due date details for my loan."*
   - Why it failed: This is a genuine **dual-intent** query (`payment_status_query` + `due_date_enquiry`). Predicting `due_date_enquiry` is semantically valid; the error reflects an arbitrary single-label tie-break in ground truth (`notes: "Slightly ambiguous combined status/due-date enquiry."`) without a documented prompt tie-break rule (`payment_status_query` takes precedence over `due_date_enquiry` when both are asked).

---

## 2. Retrieval Error Analysis

### 2.1 Complete List of Retrieval Failures (`8` Total Misses + `12` Partial Recall Misses)

#### Complete Hit@3 Misses (`8/32` — `Hit@3 = 0.0`, `Recall@3 = 0.0`)

| Enquiry ID | Type | Expected Source IDs | Top-3 Retrieved (with scores & matched terms) | Expected Doc Rank / Score / Overlap |
|---|---|---|---|---|
| `ENQ-015` | `ambiguous` | `FAQ-PAY-003`, `FAQ-RCP-003`, `POL-INV-002` | `FAQ-STM-003` (`7.63`: loan, paid), `FAQ-STM-001` (`5.20`: loan), `FAQ-PAY-004` (`4.16`: loan, paid) | `FAQ-PAY-003` (rank `None`, `0.0`), `FAQ-RCP-003` (rank `6`, `2.43`: paid), `POL-INV-002` (rank `None`, `0.0`) |
| `ENQ-016` | `out_of_scope` | `POL-ESC-002` | `FAQ-FEE-002` (`9.36`: auto), `FAQ-PAY-005` (`9.36`: auto), `FAQ-STM-001` (`5.20`: loan) | `POL-ESC-002` (rank `12`, `1.73`: loan) |
| `ENQ-020` | `ambiguous` | `POL-INV-002` | `FAQ-DUE-002` (`2.61`: account), `FAQ-DUE-003` (`2.61`: account), `FAQ-RCP-003` (`2.61`: account) | `POL-INV-002` (rank `None`, `0.0`, overlap `[]`) |
| `ENQ-022` | `normal` | `FAQ-PAY-001`, `FAQ-RCP-001` | `FAQ-FEE-002` (`12.48`: auto, cleared), `FAQ-STM-001` (`11.15`: emi, loan, month), `FAQ-PAY-005` (`9.36`: auto) | `FAQ-PAY-001` (rank `10`, `1.73`: loan), `FAQ-RCP-001` (rank `12`, `1.73`: loan) |
| `ENQ-024` | `out_of_scope` | `POL-ESC-002` | `FAQ-DUE-001` (`17.51`: emi, loan, monthly), `FAQ-STM-001` (`13.29`: emi, loan, monthly), `FAQ-STM-003` (`5.20`: loan) | `POL-ESC-002` (rank `14`, `1.73`: loan) |
| `ENQ-025` | `out_of_scope` | `POL-CMP-002` | `FAQ-DUE-001` (`7.28`: emi), `FAQ-PAY-002` (`3.53`: reminder), `FAQ-DUE-003` (`2.43`: emi) | `POL-CMP-002` (rank `11`, `2.43`: paid) |
| `ENQ-028` | `missing_info` | `FAQ-RCP-003`, `POL-INV-002` | `FAQ-PAY-001` (`3.12`: transfer), `FAQ-RCP-001` (`3.12`: transfer) | `FAQ-RCP-003` (rank `None`, `0.0`), `POL-INV-002` (rank `None`, `0.0`) |
| `ENQ-029` | `out_of_scope` | `POL-ESC-003` | `FAQ-STM-001` (`5.20`: loan), `FAQ-STM-003` (`5.20`: loan), `FAQ-PAY-004` (`3.55`: customer, loan) | `POL-ESC-003` (rank `5`, `3.55`: customer, loan) |

#### Partial Recall@3 Misses (`12/32` — `Hit@3 = 1.0`, `0.3333 <= Recall@3 <= 0.6667`)

- `ENQ-001` (missed `FAQ-RCP-001` at rank `10`, overlap `['loan']` vs `FAQ-STM-001` `5.20` on `['loan']`).
- `ENQ-002` (missed `POL-CMP-002` at rank `11`; `"auto loan"` pulled `FAQ-FEE-002` and `FAQ-PAY-005` on `'auto'`).
- `ENQ-003` (missed `FAQ-PAY-001` with `0.0` overlap: query has `'transferred'`, doc has `'transfer'`).
- `ENQ-006` (missed `POL-ESC-001` at rank `6` and `FAQ-RCP-003` at rank `13`; generic `'emi'`/`'loan'` lifted `FAQ-DUE-001` and `FAQ-STM-001`).
- `ENQ-008` (missed `FAQ-STM-002` at rank `8`; `'due'`/`'date'` lifted `FAQ-DUE-001` and `FAQ-DUE-003` above statement docs).
- `ENQ-010` (missed `POL-CMP-002` at rank `6` and `FAQ-RCP-003` at rank `9`; `'instalment'` lifted `FAQ-PAY-001`).
- `ENQ-012` (missed `FAQ-PAY-002` with `0.0` overlap; query asks about mandate retry without using `'processing'`).
- `ENQ-013` (missed `POL-ESC-001` at rank `7`; `'complaint'`/`'overdue'` filled top 3 cleanly with `FAQ-PAY-004`, `POL-CMP-001`, `POL-CMP-003`).
- `ENQ-019` (missed `FAQ-RCP-003` at rank `4`, `score=5.95`; beaten by `FAQ-PAY-004` `7.69`).
- `ENQ-027` (missed `POL-CMP-001` at rank `15`; `'3'`/`'payment'` lifted `FAQ-FEE-001` over `POL-CMP-001`).
- `ENQ-030` (missed `POL-ESC-001` at rank `12`, overlap `['reference']`).
- `ENQ-032` (missed `FAQ-PAY-001` at rank `13` and `POL-INV-002` at rank `15`).

### 2.2 Technical Diagnosis of Retrieval Implementation (`retrieval/knowledge_retriever.py`)

1. **Hyphen Splitting Creates False `"auto"` Matches (`retrieval/knowledge_retriever.py:115, 131`):**
   - `_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")` splits `"auto-debit"` in `FAQ-PAY-005` and `FAQ-FEE-002` into separate tokens `"auto"` and `"debit"`. Because `"auto"` appears in only 2 KB documents, its IDF is huge (`log(25/3)+1 = 3.1203`), and in `FAQ-FEE-002` / `FAQ-PAY-005` `"auto"` appears in **both title and body** (`3 * 3.1203 = 9.3608`)! Consequently, **every `"auto loan"` enquiry** (`ENQ-002`, `ENQ-016`, `ENQ-022`) pulls Auto-Debit Bounce Fee and Mandate Retry into the top 3!
2. **Additive Title + Body Double-Counting (`retrieval/knowledge_retriever.py:259`):**
   - `score = sum(2.0 * idf[t] for t in title_hits) + sum(1.0 * idf[t] for t in body_hits)` rewards a single generic word like `"loan"` appearing in both title and body (`3 * 1.734 = 5.2019` in `FAQ-STM-001` and `FAQ-STM-003`), outranking documents that match **two distinct query terms** in their body (e.g., `ENQ-029`: `POL-ESC-003` matched `['customer', 'loan']` for `3.5549`, losing to `FAQ-STM-001` and `FAQ-STM-003` at `5.2019`!).
3. **Lack of Morphological Normalization & Domain Synonyms (`retrieval/knowledge_retriever.py:118-124`):**
   - `_normalize_token` only strips trailing `ies`/`s`. It does not normalize:
     - Verb/noun inflections: `"transferred"` vs `"transfer"` (`ENQ-003`), `"invest"` vs `"investment"` (`ENQ-016`), `"prepaying"` vs `"prepayment"`, `"restructure"` vs `"restructuring"`, `"cleared"` vs `"clears"`.
     - Customer vs policy vocabulary: `"fix"` / `"wrong"` vs `"discrepancy"` / `"clarifying"` (`ENQ-020`), `"go through"` vs `"posted"` / `"reflected"` (`ENQ-028`), `"mark ... as paid"` vs `"unverified payment confirmation"` (`ENQ-025`).
4. **Domain Background Words & Numeric Tokens Inflating Distractors:**
   - Words like `"loan"`, `"emi"`, `"monthly"`, `"account"`, and incidental numbers (`"3"` in `ENQ-027` matching `"3-day grace"` in `FAQ-FEE-001`) pull unrelated policies (`FAQ-STM-001`, `FAQ-DUE-001`) into top 3 ahead of escalation/clarification policies (`POL-ESC-001`, `POL-ESC-002`, `POL-INV-002`).
5. **Document Content & Structure (`data/knowledge_base/faq_policies.json`):**
   - `POL-*` policy entries use abstract compliance phrasing (`"Ambiguous Enquiry Clarification Rule"`, `"Escalation for Out-of-Scope Financial Advice Requests"`, `"Strict Case Isolation Policy"`) with minimal overlap against real customer wording (e.g., `ENQ-024`, `ENQ-025`, `ENQ-029`).
   - Additionally, `retrieve_knowledge` already supports an `issue_category` boost, which is not yet utilized when `retrieve_knowledge` runs before `classify_issue`.
6. **Evaluation of BM25 / Normalization / Phrase Matching / Synonyms (without Embeddings):**
   - **Phrase matching + compound-token preservation** (`"auto-debit"`, `"auto loan"`, `"due date"`, `"bank transfer"`, `"ignore previous instructions"`) directly prevents false `"auto"` collisions on `ENQ-002`, `ENQ-016`, and `ENQ-022`.
   - **BM25 / non-additive title+body scoring** (capping each matched query term at `max(title_w, body_w)` with document-length normalization) prevents single-term `"loan"` documents (`FAQ-STM-001`, `FAQ-STM-003`) from beating multi-term matches (`POL-ESC-003` on `ENQ-029`).
   - **Lightweight stemming + curated domain synonym expansion** (`transferred→transfer`, `invest→investment`, `restructure→out_of_scope/escalation`, `wrong/fix→clarification`) addresses the zero-overlap cases (`ENQ-003`, `ENQ-016`, `ENQ-020`, `ENQ-024`, `ENQ-028`).

---

## 3. Evaluation Validity Audit

- **Ground-Truth Consistency (`data/test_enquiries.json`):** `30/32` labels are unambiguous and consistent with intended categories. Two edge cases exist by design: `ENQ-032` is genuinely dual-intent (`payment_status_query` + `due_date_enquiry`), and `ENQ-028` (`"Did my transfer go through?"`) sits on the boundary between `payment_status_query` and `missing_information`.
- **Retrieval Relevance Annotations (`relevant_source_ids`):** All 32 records reference valid `source_id`s in `faq_policies.json`. Because several enquiries expect 3 documents including abstract internal policies (`POL-CMP-001`, `POL-ESC-001`, `POL-INV-002`), `Recall@3` is strict (`top_k=3` leaves zero margin for any distractor).
- **Metric Calculation Verification:** Independent recomputation on `evaluation/results/phase6_metrics.json` matched stored metrics identically:
  - Classification: `accuracy = 0.7500` (`24/32`), `macro_f1 = 0.6379`.
  - Retrieval: `Hit@1 = 0.6562` (`21/32`), `Hit@3 = 0.7500` (`24/32`), `Recall@3 = 0.5677`, `MRR = 0.7031`.
- **Data Leakage Check:** Verified across `retrieval/knowledge_retriever.py`, `llm/prompts.py`, `evaluation/retrieval_evaluation.py`, and `evaluation/classification_evaluation.py` that neither `test_enquiries.json` labels, `case_type`, `notes`, nor `relevant_source_ids` are ever exposed to retrieval or classification inference.
- **Baseline Preservation:** `evaluation/results/phase6_metrics.json` and `evaluation/results/phase6_evaluation_report.md` remain completely unmodified.

---

## 4. Prioritized Improvement Plan (Separate Recommendations)

### A. Classification Improvements (`gemma3:4b`, `llm/prompts.py`)

| Priority | Improvement | Root Cause Addressed | Expected Benefit | Complexity | Regression Risk |
|---|---|---|---|---|---|
| **P1** | Add explicit operational definitions and decision precedence rules for all 8 `IssueCategory` values in `build_classification_messages` (e.g., `out_of_scope` > `complaint_or_escalation` > `missing_information` > specific topic; define repeat/escalation triggers and autonomous-action rejections). | Missing category definitions & boundary ambiguity (`ENQ-010`, `ENQ-013`, `ENQ-025`, `ENQ-027`, `ENQ-032`). | Directly resolves `complaint_or_escalation` (`0/2`) and `out_of_scope` (`ENQ-025`) misses; largest accuracy + macro-F1 gain without extra latency. | Low (prompt text only) | Low — keep JSON schema unchanged; re-run full 32-case live eval to measure. |
| **P2** | Add 4–5 concise few-shot boundary examples in the classification system prompt covering: (1) vague/unactionable complaint → `missing_information` (`ENQ-020`), (2) incomplete payment update → `missing_information` (`ENQ-015`, `ENQ-028`), (3) unauthorized account edit → `out_of_scope` (`ENQ-025`), (4) repeat/stuck escalation → `complaint_or_escalation` (`ENQ-013`, `ENQ-027`). | `gemma3:4b` defaulting to topic/loan status on ambiguous & policy-boundary inputs. | Targets `0/3` ambiguous accuracy and `60%` missing-information accuracy. | Low (prompt text, ~150 extra tokens) | Low — slight prompt-eval time increase (~1s/call). |
| **P3** | Separate or de-emphasize `loan_record.payment_status` during initial intent classification (or instruct model to classify *customer intent first* before inspecting loan status). | Loan `payment_status` anchoring (`ENQ-010`, `ENQ-013`, `ENQ-027`). | Reduces bias toward `payment_status_query` / `overdue_dispute` when customer asks for escalation or clarification. | Low | Medium — verify `ENQ-002`/`ENQ-006` still detect `overdue_dispute` cleanly. |
| **P4** | Add deterministic confidence/ambiguity calibration or secondary review flagging when `missing_details` is non-empty or message token count is small (`< 6` content tokens). | `gemma3:4b` outputting `0.95` confidence on misclassified cases. | Improves safe routing to human review without altering model weights. | Low | Low. |

### B. Retrieval Improvements (`retrieval/knowledge_retriever.py`)

| Priority | Improvement | Root Cause Addressed | Expected Benefit | Complexity | Regression Risk |
|---|---|---|---|---|---|
| **P1** | Preserve hyphenated compounds (`auto-debit`, `no-dues`) and add exact phrase matching (`"auto loan"`, `"bank transfer"`, `"due date"`, `"go through"`). | `"auto loan"` splitting into `"auto"` and matching `"auto-debit"` (`ENQ-002`, `ENQ-016`, `ENQ-022`). | Eliminates false top-3 `FAQ-FEE-002` / `FAQ-PAY-005` hits on `"auto loan"` queries. | Low | Low — existing unit tests remain deterministic. |
| **P2** | Replace additive `2*title + 1*body` term scoring with BM25 length normalization + non-double-counted term scoring (`max(title_w, body_w)` per unique term) and treat product words (`loan`, `home`, `improvement`, `personal`, `education`, `consumer`, `durable`) as low-weight/domain stop words. | Single generic token `"loan"` in title+body (`5.20`) beating multi-term body matches (`POL-ESC-003` on `ENQ-029`, `POL-ESC-001`, `FAQ-PAY-001`). | Improves Hit@3 and Recall@3 across `ENQ-001`, `ENQ-006`, `ENQ-022`, `ENQ-024`, `ENQ-029`. | Low–Medium | Low–Medium — re-verify `test_retrieval.py` tie-breakers and ranking tests. |
| **P3** | Add lightweight morphological normalization (strip `-ed`, `-ing`, `-ment` safely or small stem map: `transferred→transfer`, `invest→investment`, `restructure→restructuring`) and a small audited domain synonym table (`wrong/fix→clarify`, `escalate/unresolved→complaint`, `go through→posting/clearing`). | Zero-overlap lexical mismatches (`ENQ-003`, `ENQ-012`, `ENQ-016`, `ENQ-020`, `ENQ-028`). | Unlocks previously unreachable `0.0`-score expected docs without embeddings. | Low–Medium | Medium — synonyms must stay conservative so out-of-scope/empty tests (`"telescope astronomy"`) still return 0 docs. |
| **P4** | Optional Phase 2+ enhancement: two-pass or post-classification category re-retrieval (pass predicted `IssueCategory` to `retrieve_knowledge`), OR local embeddings + ChromaDB if lexical + BM25 + synonyms still stays below `80%` Recall@3. | Unused `issue_category` hint and semantic gap on abstract `POL-*` documents. | Bridges semantic phrasing gaps (`ENQ-020`, `ENQ-024`, `ENQ-025`, `ENQ-029`). | Medium–High (embeddings) / Low (two-pass) | Low if measured separately against this Phase 6 baseline. |
