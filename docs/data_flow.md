# Project 4 – Data Flow Specification

This document traces how a synthetic customer enquiry moves through the Agentic Financial Workflow and how evidence, model outputs, approval decisions, and audit records are handled at each stage.

---

## 1. End-to-End Flow

1. **Operator Intake (`app.py` → `validate_input`):**
   - The operator selects a synthetic `case_id` (e.g., `CASE-010`) from the dropdown and enters a fictional customer message.
   - `validate_input` creates a row in `workflow_runs` (`current_state="RUNNING"`) and records `WORKFLOW_STARTED` in `audit_events`.
   - `CustomerEnquiryInput` and `validate_case_identifier` validate message length, alphanumeric content, and `^CASE-\d{3,}$` format. Invalid inputs log `INPUT_REJECTED` and route directly to `finalize_workflow` (`FAILED_VALIDATION`).

2. **Case-Scoped Loan Retrieval (`retrieve_loan`):**
   - Receives **only** the validated `case_id` (never `enquiry_text`).
   - Queries `synthetic_loans` with a parameterized `WHERE case_id = ?` statement and wraps the single record in `LoanRetrievalResult` (`source_id = "LOAN-CASE-XXX"`).
   - Unknown cases (`CASE-999`) return `found=False`, log `LOAN_RETRIEVAL_FAILED`, and terminate via `finalize_workflow` (`FAILED_LOAN_NOT_FOUND`) without invoking knowledge retrieval or any LLM.

3. **Deterministic Knowledge Retrieval (`retrieve_knowledge`):**
   - Receives only `enquiry_text` (never touches SQLite or `synthetic_loans`).
   - Tokenizes and ranks `data/knowledge_base/faq_policies.json` via IDF-weighted keyword overlap, returning top 3 `KnowledgeDocument` matches in `KnowledgeRetrievalResult` with `source_ids` preserved.

4. **Sequential Local LLM Pipeline (`classify_issue` → `analyse_case` → `draft_response`):**
   - **`classify_issue`:** Wraps `enquiry_text` in `<untrusted_customer_message>` tags alongside the synthetic loan fields and produces a bounded `ClassificationResult` (`IssueCategory`, `confidence`, `rationale`, `urgency`, `missing_details`).
   - **`analyse_case`:** Wraps both `enquiry_text` and retrieved policy passages (`<untrusted_policy_document>`) as untrusted data and produces `CaseAnalysisResult` (`summary`, `evidence` items with `source_id`, `discrepancy_identified`, `missing_information`, `recommended_next_step`, `requires_human_review`).
   - **`draft_response`:** Uses the verified loan record, retrieved evidence, classification, and analysis to generate `ResponseDraft` (`draft_text`, `citations`, `unsupported_claims`), while deterministic node code forces `approval_status="pending"`.

5. **Deterministic Quality Gate (`quality_gate`):**
   - Validates Pydantic contracts, confidence bounds, non-empty draft text, `unsupported_claims == []`, citation membership against retrieved `source_ids`, absence of unverified payment confirmations or prohibited financial actions, and conservative handling of missing-evidence/out-of-scope cases.
   - Preserves `original_draft_text` in both workflow state and SQLite without overwriting it on subsequent edits.
   - If failed: sets `approval_status="blocked_quality_gate"`, `workflow_status="FAILED_QUALITY_GATE"`, and terminates via `finalize_workflow`.

6. **Human Approval Interrupt & Resume (`human_approval`):**
   - `quality_gate` logs `APPROVAL_REQUESTED` and `APPROVAL_PAUSED`, updates `workflow_runs` to `PENDING_APPROVAL`, and transitions to `human_approval`.
   - `human_approval` calls `interrupt(...)`, persisting the full serializable `Phase3WorkflowState` in `data/p4_checkpoints.db` under `thread_id = workflow_run_id`.
   - When the reviewer submits **Approve**, **Reject**, or **Edit and resubmit** (`Command(resume=...)`), LangGraph resumes directly at `human_approval` without re-executing `classify_issue`, `analyse_case`, or `draft_response`:
     - **Approve:** Sets `approval_status="approved"`, records `approved_draft_text` and `approval_timestamp`, logs `DRAFT_APPROVED`, and proceeds to `finalize_workflow`.
     - **Reject:** Requires non-empty rejection reason, sets `approval_status="rejected"`, leaves `approved_draft_text=None`, logs `DRAFT_REJECTED`, and proceeds to `finalize_workflow` (`REJECTED`).
     - **Edit and resubmit:** Stores `edited_draft_text` separately, preserves `original_draft_text`, invalidates prior approval, increments `approval_attempt`, logs `DRAFT_EDITED` + `APPROVAL_RESUBMITTED`, and routes back to `quality_gate` for revalidation and a second approval pause.

7. **Finalization & Audit (`finalize_workflow`):**
   - Verifies anti-bypass invariants (passed quality gate + valid `HumanApprovalDecision` matching `workflow_run_id` + matching `approval_history` entry).
   - Writes final `workflow_status`, `workflow_summary`, and `completed_at` to `workflow_runs`, and appends `WORKFLOW_FINALIZED` plus `WORKFLOW_COMPLETED` or `WORKFLOW_TERMINATED` to `audit_events`.
