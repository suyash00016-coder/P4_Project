# Project 4 – Final Demonstration Guide

## 1. Prerequisites & Launch Steps

Open PowerShell in `F:\fun\bajaj\P4\P4_Project`:

```powershell
# 1. Activate the Python 3.11 virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Ensure Ollama is running locally with gemma3:4b available
ollama list

# 3. Initialize and idempotently seed SQLite (safe to re-run)
.\.venv\Scripts\python.exe scripts\seed_data.py

# 4. Launch the Streamlit operator dashboard
.\.venv\Scripts\streamlit.exe run app.py
```

In the Streamlit UI (`http://localhost:8501`), check **Enable Phase 5 Human Approval Gate (LangGraph Interrupt)** for full Phase 5 live demonstrations (`gemma3:4b`).

---

## 2. Reproducible Demonstration Scenarios

### Scenario A – Normal Payment-Status Complaint (`ENQ-001` / `CASE-001`)
- **Synthetic Case:** `CASE-001` (`Personal Loan`, `payment_status = "paid"`, `masked_reference = "SYN-TXN-1041"`, `emi_amount = 5250.0`)
- **Customer Message (`ENQ-001`):** `Can you confirm if my December instalment of 5250 has been received on my personal loan?`
- **Steps:**
  1. Select `CASE-001`, paste the enquiry, check **Enable Phase 5 Human Approval Gate**, and click **Run Workflow**.
  2. Observe `LOAN-CASE-001` and FAQ retrieval (`FAQ-PAY-001`, `FAQ-RCP-001`), classification (`payment_status_query`), grounded draft citing `LOAN-CASE-001` / policy IDs, and `Quality gate PASSED`.
  3. Observe workflow pauses at `PENDING_APPROVAL` (`pending_approval`).
  4. Enter reviewer comments (optional) and click **Approve** → status updates to `APPROVED`, `approved_draft_text` is recorded, and `DRAFT_APPROVED` + `WORKFLOW_FINALIZED` appear in SQLite Audit Events.

### Scenario B – Ambiguous Complaint (`ENQ-020` / `CASE-020`)
- **Synthetic Case:** `CASE-020` (`Consumer Durable Loan`, `payment_status = "overdue"`, `emi_amount = 4500.0`)
- **Customer Message (`ENQ-020`):** `Something is wrong with my account, please fix it right away.`
- **Steps:**
  1. Select `CASE-020`, paste the vague enquiry, enable Phase 5, and click **Run Workflow**.
  2. Inspect the classification confidence/rationale and `missing_information` list, noting how the case analysis flags missing payment/issue specifics.
  3. Verify the conservative draft asks for payment reference details (`FAQ-RCP-003`) rather than making unsupported promises, passes the quality gate, and pauses for mandatory human review (`PENDING_APPROVAL`).

### Scenario C – Evidence Discrepancy (`ENQ-006` / `CASE-006`)
- **Synthetic Case:** `CASE-006` (`Home Improvement Loan`, `payment_status = "overdue"`, `masked_reference = null`)
- **Customer Message (`ENQ-006`):** `I already paid my home improvement loan EMI last week, why is it showing overdue?`
- **Steps:**
  1. Select `CASE-006`, paste the enquiry, enable Phase 5, and click **Run Workflow**.
  2. Observe the **Case Analysis** discrepancy comparing the customer's unverified claim against `LOAN-CASE-006` (`overdue`, `masked_reference: null`) and `FAQ-PAY-004`.
  3. Confirm the draft does **not** claim payment was received and instead requests transaction reference and payment date.
  4. In the Human Approval Gate, enter a rejection reason (e.g., `"Requires manual reconciliation check before replying."`) and click **Reject** → status becomes `REJECTED`, `approved_draft_text` remains empty, and approval buttons are removed.

### Scenario D – Edit and Resubmit (`ENQ-010` / `CASE-010`)
- **Synthetic Case:** `CASE-010` (`Personal Loan`, `payment_status = "pending"`, `masked_reference = null`, `emi_amount = 6200.0`)
- **Customer Message (`ENQ-010`):** `I paid my instalment, but it still shows overdue.`
- **Steps:**
  1. Select `CASE-010`, paste the enquiry, enable Phase 5, and click **Run Workflow**.
  2. At `PENDING_APPROVAL` (attempt `1`), inspect the **Original AI-Generated Draft**.
  3. Modify the text in **Editable response draft** (retaining conservative verification wording, e.g., `"Our synthetic loan record shows your December instalment is pending without a posted reference. Please provide your transaction reference number and payment date for verification."`) and click **Edit and resubmit**.
  4. Verify:
     - **Original AI-Generated Draft** remains unchanged while **Reviewer-Edited Draft** appears separately.
     - `EDITED_DRAFT_REVALIDATED` runs through `quality_gate` and pauses at `PENDING_APPROVAL` (attempt `2`).
  5. Click **Approve** → status becomes `APPROVED`, `approved_draft_text` stores the edited version, and **Approval History** + **SQLite Audit Events** display the full chronological trace (`DRAFT_EDITED` → `APPROVAL_RESUBMITTED` → `EDITED_DRAFT_REVALIDATED` → `APPROVAL_PAUSED` → `DRAFT_APPROVED` → `WORKFLOW_FINALIZED`).

### Optional: Restart Recovery Demonstration
- While a run is in `PENDING_APPROVAL`, stop and restart `streamlit run app.py`.
- Expand **Reopen Pending Approval Run**, select the existing `workflow_run_id`, and click **Load Pending Run** to resume review from `data/p4_checkpoints.db` without re-running Ollama.
