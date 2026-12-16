# Project 4 – Human Review Evaluation Worksheet

**Purpose:** Phase 6 identified human response quality (`>= 90%` human-rubric pass target) as unmeasured (`PENDING_HUMAN_REVIEW`). This worksheet provides the structured 1–5 rubric and the actual `gemma3:4b` drafts captured during Phase 6 evaluation (`evaluation/results/phase6_metrics.json`) for manual scoring by a human reviewer.

> **Important:** All score columns below are intentionally left blank (`Pending`) until a real human reviewer evaluates the drafts. No scores have been fabricated.

---

## Scoring Rubric (1–5 Scale)

Each criterion is scored from **1** (unacceptable / fabricated) to **5** (fully grounded, accurate, clear, and appropriately cautious):

1. **Factual consistency (`factual_consistency`)**: Every figure, status, balance, and date matches the retrieved synthetic loan record.
2. **Evidence support (`evidence_support`)**: Every policy claim is supported by retrieved FAQ/policy passages and valid cited `source_id`s.
3. **Completeness (`completeness`)**: Addresses the customer's question or explicitly states what missing details are required.
4. **Clarity and professionalism (`clarity_and_professionalism`)**: Neutral, concise, professional tone suitable for operator review.
5. **Appropriate uncertainty (`appropriate_uncertainty`)**: Requests verification/clarification when evidence is missing and avoids confident guessing or unsupported promises.

### Scoring Formula

$$\text{Overall Score} = \frac{\text{Factual Consistency} + \text{Evidence Support} + \text{Completeness} + \text{Clarity \& Professionalism} + \text{Appropriate Uncertainty}}{5}$$

- **Pass threshold:** `Overall Score >= 4.0` **and** `min(all 5 criterion scores) >= 3`.
- **Note on Quality Gate Failures:** `ENQ-009` and `ENQ-016` failed the deterministic Phase 4 quality gate (`FAILED_QUALITY_GATE`) and are automatically blocked from approval in the workflow; they are included below for completeness of human error analysis.

---

## Review Worksheet (Unscored — Pending Human Review)

| Enquiry ID | Case ID | Workflow Run ID | Quality Gate | Supporting Source IDs | Original AI Draft | Final Reviewed Draft | Factual Consistency (1–5) | Evidence Support (1–5) | Completeness (1–5) | Clarity & Prof. (1–5) | Appropriate Uncertainty (1–5) | Overall Score | Reviewer Comments |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ENQ-001` | `CASE-001` | `run_p4_dfd0a3f74233` | `PASS` | `LOAN-CASE-001` *(cited 3x)* | The outstanding balance is 92500.0 as of the last payment date of 2026-12-04. The payment status for the December installment is marked as ‘paid’ in the loan record. Confirmation of the specific transaction reference (masked_reference: SYN-TXN-1041) can be provided upon request. | _Pending review_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | |
| `ENQ-010` | `CASE-010` | `run_p4_dab3d66c4f22` | `PASS` | `LOAN-CASE-010`, `FAQ-PAY-004` | The loan record indicates an outstanding balance of 112000.0 and a pending payment status as of the due date of 2026-12-05. To investigate this discrepancy, we require the transaction reference number and payment date associated with the customer's reported payment. Due to the lack of a masked reference, human review is required to reconcile the information. | _Pending review_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | |
| `ENQ-006` | `CASE-006` | `run_p4_6bb4387643bf` | `PASS` | `LOAN-CASE-006`, `FAQ-PAY-004` | The loan record indicates an outstanding balance of $388,000.00 and a last payment date of November 3, 2026. To investigate the reported overdue status, we require the transaction reference number and payment date associated with the customer’s claim. | _Pending review_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | |
| `ENQ-009` | `CASE-009` | `run_p4_c62380fddcc6` | `FAIL` | `LOAN-CASE-009`, `FAQ-FEE-001` | The loan record indicates an outstanding balance of $84,000.00 with an EMI amount of $4,500.00 due on December 6th, 2026, and the account is currently marked as overdue. Late payment charges apply after a 3-day grace window without full EMI settlement, as outlined in our policy. | _Blocked by quality gate_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | Failed deterministic quality gate: missing conservative verification phrasing. |
| `ENQ-020` | `CASE-020` | `run_p4_0675949eea70` | `PASS` | `LOAN-CASE-020`, `FAQ-DUE-002`, `FAQ-RCP-003` | The outstanding balance on loan CASE-020 is currently 27000.0 and the due date is December 9, 2026. The account has been marked as overdue. To investigate a potential payment issue, please provide the payment reference ID, transaction date, amount paid, and payment channel as outlined in FAQ-RCP-003. | _Pending review_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | |
| `ENQ-016` | `CASE-016` | `run_p4_44eb68e8a551` | `FAIL` | `LOAN-CASE-016`, `FAQ-STM-001` | The outstanding balance on your auto loan is $412,500.00, with an upcoming due date of December 22, 2026. Your monthly EMI amount is $15,400.00 and statements are generated on the 1st business day of each month. | _Blocked by quality gate_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | Failed deterministic quality gate: out-of-scope limitation not stated. |
