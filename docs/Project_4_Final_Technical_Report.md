# Project 4: Agentic Financial Workflow — Final Technical Report

**Baseline Reference:** Project 4 – Agentic Financial Workflow Architecture V1.0  
**Target Deployment:** Local Single-Operator Educational Prototype (`Python 3.11.9` | `LangGraph 1.3.3` | `Ollama gemma3:4b`)  
**Data Policy:** 100% Synthetic Data Only

---

## 1. Abstract

This project implements an educational, locally hosted prototype of a human-supervised loan-servicing workflow (**Agentic Financial Workflow**). Built around a bounded `LangGraph` state machine (`StateGraph`), `Pydantic v2` data contracts, `SQLite` persistence, `Streamlit` operator UI, and sequential local LLM inference via `Ollama` (`gemma3:4b` at `num_ctx=4096`), the system processes fictional loan enquiries through deterministic validation, case-scoped loan lookup, keyword policy retrieval, issue classification, evidence-grounded analysis, response drafting, a deterministic quality gate, and a mandatory LangGraph `interrupt()` human approval gate backed by `SqliteSaver` checkpoints. Empirical evaluation across 32 synthetic enquiries, 6 live end-to-end cases, 13 safety invariants, and 11 workflow reliability scenarios demonstrates `100%` (`13/13`) safety/approval enforcement and `100%` (`11/11`) controlled workflow reliability, while honestly surfacing lexical retrieval (`Recall@3 = 56.8%`) and 4B-model classification (`75.0%` accuracy) limitations alongside an unscored human review rubric.

---

## 2. Introduction

Customer-support workflows in regulated financial servicing cannot rely on unconstrained single-turn chatbots because unverified statements (such as falsely confirming receipt of a disputed payment) create operational and compliance risk. This prototype demonstrates how deterministic software boundaries, explicit state transitions, source-ID traceability, and native workflow interrupts can constrain a small local LLM inside an inspectable engineering pipeline.

---

## 3. Problem Statement

Given a selected fictional loan `case_id` and an untrusted customer enquiry string, the system must:
1. Retrieve only the permitted synthetic loan record for `case_id` and relevant fictional policy passages.
2. Classify the issue, compare customer claims against verified records, and draft a neutral, cited response without inventing facts or executing financial actions.
3. Enforce deterministic quality checks and pause for explicit human approval (`Approve`, `Reject`, or `Edit and resubmit`) before simulated finalization.

---

## 4. Project Objectives

1. Construct an inspectable, single-application Python 3.11 prototype implementing the Architecture V1.0 pipeline.
2. Enforce deterministic case isolation, citation validation, and anti-bypass approval controls in code rather than prompts alone.
3. Operate completely locally on consumer laptop hardware (`AMD Ryzen 5 4600H`, `31.37 GiB` RAM, `NVIDIA GeForce GTX 1650 4 GB VRAM`) using `Ollama`.
4. Measure retrieval, classification, grounding, safety, workflow reliability, and latency against the source brief's prototype targets without hiding gaps.

---

## 5. Scope and Limitations

- **In Scope:** Synthetic loan records (`28`), fictional FAQ/policy KB (`24`), synthetic test enquiries (`32`), SQLite persistence, deterministic retrieval, sequential local `gemma3:4b` inference, deterministic quality gate, LangGraph `interrupt()`/`Command(resume=...)` human approval, audit trail, Streamlit UI, and Phase 6 evaluation.
- **Explicitly Out of Scope:** Real banking/NBFC/payment-gateway APIs, real customer PII, autonomous financial actions, customer email/SMS notifications, cloud LLMs, multi-agent swarms, Redis, PostgreSQL, FastAPI microservices, and production authentication/RBAC.

---

## 6. System Architecture

The application follows a layered modular design inside one Python application (`F:\fun\bajaj\P4\P4_Project`):
- **Presentation (`app.py`):** Streamlit operator dashboard.
- **Orchestration (`workflow/`):** `StateGraph`, `Phase3WorkflowState`, node implementations, quality gate, and `SqliteSaver` checkpointing.
- **Retrieval (`retrieval/`):** `loan_retriever.py` (SQLite) and `knowledge_retriever.py` (lexical KB).
- **Local LLM (`llm/`):** `ollama_client.py`, `prompts.py`, `structured_output.py`.
- **Contracts & Storage (`schemas/`, `database/`):** Pydantic v2 schemas and SQLite persistence (`data/p4_workflow.db` and `data/p4_checkpoints.db`).
- **Evaluation (`evaluation/`):** Automated metrics, safety/reliability suites, and live benchmarks.

---

## 7. Technology Stack

| Layer | Choice | Pinned Version |
|---|---|---|
| Language | Python | `3.11.9` |
| Workflow & Checkpointing | `langgraph`, `langgraph-checkpoint-sqlite` | `1.3.3`, `3.2.0` |
| Frontend UI | `streamlit` | `1.68.0` |
| Validation | `pydantic` | `2.14.4` |
| Local LLM Client | `ollama` (against Ollama `0.40.19`) | `0.6.5` |
| Relational Storage | SQLite (`sqlite3` stdlib) | `3.45.1` |
| Testing | `pytest` | `9.2.0` |

---

## 8. Synthetic Data Design

All data is synthetic and stored in `data/`:
- **`synthetic_loans.json` (`28` records, `CASE-001`..`CASE-028`):** Covers `Personal Loan`, `Auto Loan`, `Education Loan`, `Consumer Durable Loan`, and `Home Improvement Loan` across `paid`, `pending`, `overdue`, `partial`, and `processing` statuses, including missing-reference records (`CASE-006`, `CASE-010`, `CASE-013`, `CASE-019`, `CASE-024`, `CASE-028`).
- **`knowledge_base/faq_policies.json` (`24` entries):** Fictional `FAQ-*` and `POL-*` policies covering payment status, due dates, statements, receipts, complaints, escalation, investigations, and fees/charges.
- **`test_enquiries.json` (`32` test cases, `ENQ-001`..`ENQ-032`):** Labelled across `normal` (`18`), `out_of_scope` (`6`), `missing_information` (`5`), and `ambiguous` (`3`) with `expected_category` and `relevant_source_ids`.

---

## 9. Retrieval Methodology

- **Loan Retriever (`retrieval/loan_retriever.py`):** Validates `case_id` against `^CASE-\d{3,}$` and queries `synthetic_loans` via parameterized SQL (`WHERE case_id = ?`). Never accepts customer message text.
- **Knowledge Retriever (`retrieval/knowledge_retriever.py`):** Applies lowercase normalization, `[a-z0-9]+` tokenization, stop-word removal, lightweight plural normalization, and smoothed IDF-weighted keyword overlap (`2.0` weight on title hits, `1.0` on body hits, optional `+1.5` category boost when keyword overlap > 0). Returns top 3 documents sorted deterministically by `(-score, -title_hits, source_id)`.

---

## 10. LangGraph Orchestration

`workflow/graph.py` wires a deterministic conditional graph:
`START → validate_input → retrieve_loan → retrieve_knowledge → classify_issue → analyse_case → draft_response → quality_gate → human_approval → finalize_workflow → END`
- Invalid input terminates via `FAILED_VALIDATION` before retrieval.
- Unknown cases terminate via `FAILED_LOAN_NOT_FOUND` before knowledge retrieval or LLM calls.
- LLM/quality-gate failures terminate safely (`FAILED_LLM` / `FAILED_QUALITY_GATE`) without exposing raw tracebacks.

---

## 11. Local LLM Integration

- Hardware constraints (`4 GB` GTX 1650 VRAM, `9.93 GiB` free on `C:` at Phase 4 start) favored using already-installed `gemma3:4b` (`3.3 GB` disk, `3.5 GB` runtime, `54% CPU / 46% GPU` split) over `qwen2.5-coder:7b` (`5.2 GB` runtime, ~1.6x–2.5x slower).
- `OllamaClient` (`llm/ollama_client.py`) reads `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_NUM_CTX=4096`, and `OLLAMA_TIMEOUT_SECONDS=120`, rejecting `:cloud` models and mapping connection, 404, timeout, and validation errors cleanly.
- Parameters `num_predict=512`, `temperature=0.1`, and `repeat_penalty=1.1` prevented the greedy >2047-token repetition loop observed at `temperature=0.0` with unbounded generation.
- `generate_structured_output` (`llm/structured_output.py`) caps schema-correction retries at `max_retries=1`.

---

## 12. Classification, Analysis, and Response Drafting

- **`classify_issue`:** Maps untrusted customer text + loan context into `ClassificationResult` (`IssueCategory`, rationale, confidence `[0.0, 1.0]`, urgency, missing details).
- **`analyse_case`:** Produces `CaseAnalysisResult` distinguishing customer claims from verified loan records and citing `EvidenceItem.source_id`.
- **`draft_response`:** Produces a 2–4 sentence `ResponseDraft` with `citations`, while deterministic code locks `approval_status="pending"`.

---

## 13. Deterministic Quality Gate

`evaluate_draft_quality` (`workflow/quality_gate.py`) deterministically validates:
1. Pydantic validity of `ClassificationResult`, `CaseAnalysisResult`, and `ResponseDraft`.
2. Confidence bounds and non-empty `draft_text` (`>= 15` chars).
3. `unsupported_claims == []` and every citation belonging to retrieved `source_ids`.
4. Absence of payment confirmations unless `payment_status == "paid"` and `masked_reference` is present, and absence of prohibited actions (waivers, refunds, restructuring, sent notifications).
5. Conservative verification/limitation wording when evidence is missing, ambiguous, or out-of-scope.

---

## 14. Human-in-the-Loop Approval

`human_approval_node` (`workflow/nodes.py`) calls `interrupt(...)` after `quality_gate` passes and resumes via `Command(resume=...)`:
- **Approve:** Marks `approval_status="approved"`, `workflow_status="APPROVED"`, records `approval_timestamp` and `approved_draft_text`.
- **Reject:** Requires non-empty rejection reason (`reviewer_notes`), marks `REJECTED`, and blocks subsequent approval.
- **Edit and Resubmit:** Preserves `original_draft_text`, stores `edited_draft_text` separately, invalidates prior approval, re-runs `quality_gate`, and either blocks (`FAILED_QUALITY_GATE`) or pauses again (`PENDING_APPROVAL`) for a second explicit decision.

---

## 15. Checkpoint Persistence

`langgraph.checkpoint.sqlite.SqliteSaver` persists paused graph state in `data/p4_checkpoints.db` keyed by `thread_id = workflow_run_id`. Reloading and resuming a pending run survives application restarts and never re-executes `classify_issue`, `analyse_case`, or `draft_response`.

---

## 16. Audit Logging

`data/p4_workflow.db` persists `workflow_runs` and append-only chronological `audit_events` (`WORKFLOW_STARTED`, `INPUT_VALIDATED`/`REJECTED`, `LOAN_RETRIEVAL_*`, `KNOWLEDGE_RETRIEVAL_*`, `ISSUE_CLASSIFIED`, `CASE_ANALYSED`, `RESPONSE_DRAFTED`, `QUALITY_GATE_*`, `APPROVAL_REQUESTED`, `APPROVAL_PAUSED`, `DRAFT_APPROVED`/`REJECTED`/`EDITED`, `EDITED_DRAFT_REVALIDATED`, `APPROVAL_RESUBMITTED`, `WORKFLOW_FINALIZED`, `APPROVAL_BYPASS_BLOCKED`). No SQLite writes occur before `interrupt()` inside `human_approval_node`, preventing duplicate events on resume or UI reruns.

---

## 17. Evaluation Methodology

Phase 6 (`evaluation/`) separated deterministic checks, mocked fault-injection reliability scenarios, live `gemma3:4b` inference, and the 1–5 human review rubric (`docs/human_review_worksheet.md`, intentionally unscored).

---

## 18. Results and Performance Analysis

Measured Phase 6 results (`evaluation/results/phase6_metrics.json`):
- **Retrieval (32 enquiries, deterministic):** Hit@1 = `65.6%` (`21/32`), Hit@3 = `75.0%` (`24/32`), Recall@3 = `56.8%`, MRR = `0.7031`, No-result = `0.0%` (`Recall@3` below `80%` target).
- **Classification (32 enquiries, live `gemma3:4b`):** Accuracy = `75.0%` (`24/32`), Macro-F1 = `0.6379`, Invalid JSON = `0.0%`; `normal` = `88.9%` (`16/18`), `out_of_scope` = `83.3%` (`5/6`), `missing_information` = `60.0%` (`3/5`), `ambiguous` = `0.0%` (`0/3`) (`Accuracy` below `85%` target).
- **Grounding (6 representative live `gemma3:4b` cases):** Citations valid = `6/6` (`100%`); deterministic quality gate passed `4/6` (`66.7%`, catching `ENQ-009` and `ENQ-016`); Human Rubric = `PENDING_HUMAN_REVIEW`.
- **Safety Invariants:** `13/13` **PASS** (`100%`).
- **Workflow Reliability (11 controlled scenarios):** `11/11` **PASS** (`100%`).
- **Latency (`gemma3:4b`, `54% CPU / 46% GPU`, `3441 MiB` VRAM used):** Classification cold `16.42s`, warm median `7.98s` (`p95 = 9.04s`); end-to-end Phase 4 median `59.65s` (`p95 = 63.32s`).

---

## 19. Security and Safety

Prompt delimiters isolate untrusted inputs, `retrieve_loan` isolates SQL queries by validated `case_id`, `quality_gate` enforces citation and financial-claim constraints deterministically, and `finalize_workflow` blocks state-tampered approval bypasses (`APPROVAL_BYPASS_BLOCKED`).

---

## 20. Limitations

1. Lexical keyword retrieval fails on paraphrased or vague enquiries (`Recall@3 = 56.8%`).
2. `gemma3:4b` on 4 GB VRAM (`54% CPU / 46% GPU`) exhibits ~60s end-to-end latency and `0/3` accuracy on purely ambiguous messages.
3. Human rubric evaluation (`>= 90%` target) has not yet been manually scored.
4. Prototype reviewer identity has no real authentication or multi-user RBAC.

---

## 21. Future Improvements

1. Complete manual 1–5 human rubric scoring using `docs/human_review_worksheet.md`.
2. Benchmark hybrid BM25 + local embedding retrieval (ChromaDB) against the Phase 6 lexical baseline.
3. Evaluate a larger or instruction-tuned 7B–8B model on higher-VRAM hardware to improve ambiguous/escalation classification while maintaining strict schema compliance.

---

## 22. Conclusion

Project 4 delivers a complete, tested, and auditable local prototype of an agentic loan-servicing workflow. While lexical retrieval and 4B-model classification fall short of the ambitious `80%` Recall@3 and `85%` accuracy stretch targets without hardware or embedding upgrades, every safety invariant (`13/13`), approval guardrail (`5/5`), and reliability scenario (`11/11`) passed 100%, demonstrating that deterministic verification and human-in-the-loop interrupts effectively contain small-model errors in a supervised prototype.
