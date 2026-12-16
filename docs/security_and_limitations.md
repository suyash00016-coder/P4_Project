# Project 4 – Security Controls and Prototype Limitations

## 1. Synthetic-Only Data Boundary

- All 28 loan records (`CASE-001`..`CASE-028`), 24 policy/FAQ documents, and 32 test enquiries are 100% fictional and flagged (`is_synthetic=True`).
- The Streamlit UI displays a persistent educational prototype disclaimer; no real customer PII, bank accounts, or external APIs are connected.

---

## 2. Case-Level Access Isolation

- `retrieve_loan(case_id)` validates `case_id` against `^CASE-\d{3,}$` and runs parameterized SQLite queries (`WHERE case_id = ?`).
- It does not accept `customer_message` as an argument, preventing prompt instructions inside customer text from switching or broadening database queries.
- `retrieve_knowledge` never imports `database` or reads `synthetic_loans`.

---

## 3. Prompt Injection Handling

- System prompts in `llm/prompts.py` wrap customer enquiries (`<untrusted_customer_message>`) and retrieved passages (`<untrusted_policy_document>`) as untrusted data and forbid following embedded rule-override instructions.
- Deterministic post-checks (`workflow/quality_gate.py`) enforce safety regardless of model output—rejecting fabricated or cross-case `source_id`s, unverified payment confirmations, and prohibited actions.

---

## 4. Citation Validation and Deterministic Quality Gate

- Every citation in `ResponseDraft.citations` and `CaseAnalysisResult.evidence` must belong to `{loan_result.source_id} ∪ set(knowledge_result.source_ids)`.
- Regex/rule checks reject claims of payment receipt unless `payment_status == "paid"` and `masked_reference` is non-empty, reject claims of fee waivers/refunds/restructuring/sent notifications, and require conservative wording when evidence is missing or out-of-scope.
- A failed quality gate sets `approval_status = "blocked_quality_gate"` and blocks all approval buttons and resume attempts.

---

## 5. Mandatory Human Approval Enforcement

- Drafts always start with `approval_status = "pending"` (overwriting any LLM-supplied approval field).
- Approval requires LangGraph's `interrupt()` + `Command(resume=...)` with a validated `HumanApprovalDecision` matching `workflow_run_id`.
- `finalize_workflow` blocks `APPROVED` status if `approval_decision`, `approval_history`, or `quality_gate_result.passed` is missing or tampered with (`APPROVAL_BYPASS_BLOCKED`).
- Edited drafts invalidate prior approvals and re-enter `quality_gate` before pausing again for a fresh human decision.
- Rejected or already-finalized runs cannot be re-approved via UI, API, or direct `workflow_runs.current_state` tampering (checkpoint `snapshot.next` guard blocks resume).

---

## 6. Explicit Prototype Limitations

- **Prototype Reviewer Identity:** Uses a simple text identifier (`operator_local` default) rather than production authentication, SSO, or enterprise RBAC.
- **No Real Banking or Notifications:** Cannot process payments, update balances, waive fees, or send emails/SMS.
- **Lexical Retrieval Ceiling:** Keyword retrieval achieved `75.0%` Hit@3 and `56.8%` Recall@3 (below the `80%` Recall@3 target) because paraphrased/vague enquiries may not share policy terms.
- **Small 4B Model Boundaries:** On 4 GB VRAM (`54% CPU / 46% GPU`), `gemma3:4b` achieved `75.0%` classification accuracy (`24/32`), struggled on purely ambiguous enquiries (`0/3`), and requires ~59.65s median end-to-end latency.
- **Pending Human Rubric:** Automated quality-gate checks do not replace human-rubric scoring (`docs/human_review_worksheet.md` remains unscored).
