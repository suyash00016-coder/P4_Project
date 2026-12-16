# Project 4 – Final Project Status Report

**Project:** Agentic Financial Workflow (Educational Prototype)  
**Architecture Baseline:** V1.0  
**Repository Workspace:** `F:\fun\bajaj\P4\P4_Project`

---

## 1. Implementation Phase Summary

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** | Foundation: Python `3.11.9` `.venv`, Git/`.gitignore`, Pydantic schemas, SQLite tables, 28/24/32 synthetic datasets, minimal Streamlit intake | **Complete** |
| **Phase 2** | Deterministic Retrieval: Case-scoped SQLite `loan_retriever` and IDF-weighted keyword `knowledge_retriever` | **Complete** |
| **Phase 3** | LangGraph Orchestration: `StateGraph`, typed state, conditional routing, SQLite `workflow_runs` & `audit_events` | **Complete** |
| **Phase 4** | Local LLM Intelligence: Sequential Ollama (`gemma3:4b`, `num_ctx=4096`), `classify_issue`, `analyse_case`, `draft_response`, deterministic `quality_gate` | **Complete** |
| **Phase 5** | Human-in-the-Loop Approval: `human_approval` `interrupt()`, `Command(resume=...)`, `SqliteSaver` (`data/p4_checkpoints.db`), Approve/Reject/Edit & Resubmit, anti-bypass guards | **Complete** |
| **Phase 6** | Evaluation & System Validation: Retrieval, live classification, grounding + 1–5 rubric, 13 safety invariants, 11 reliability scenarios, JSON/MD reports, UI summary | **Complete** *(Human rubric pending manual scoring)* |
| **Phase 7** | Final Demonstration, Documentation & Delivery: `docs/`, technical report, human review worksheet, demo scenarios, UI polish, final regression & smoke tests | **Complete** |

---

## 2. Final Architecture & Technology Stack

- **Single Python Application:** Streamlit UI (`app.py`) → LangGraph `StateGraph` (`workflow/`) → Deterministic Retrievers (`retrieval/`) & Local Ollama Service (`llm/`) → SQLite (`data/p4_workflow.db` + `data/p4_checkpoints.db`).
- **Stack:** `Python 3.11.9`, `langgraph==1.3.3`, `langgraph-checkpoint-sqlite==3.2.0`, `streamlit==1.68.0`, `pydantic==2.14.4`, `ollama==0.6.5`, `pytest==9.2.0`, `SQLite 3.45.1`.

---

## 3. Dataset Counts & Local Model Details

- **Synthetic Loan Records:** `28` (`CASE-001`..`CASE-028`)
- **Fictional FAQ/Policy Documents:** `24` (`FAQ-*`, `POL-*`)
- **Synthetic Test Enquiries:** `32` (`ENQ-001`..`ENQ-032`)
- **Local LLM:** `gemma3:4b` (`3.3 GB` on disk, `3.5 GB` runtime, `num_ctx=4096`, `num_predict=512`, `temperature=0.1`, `repeat_penalty=1.1`, hybrid `54% CPU / 46% GPU` on `NVIDIA GTX 1650 4 GB VRAM`).

---

## 4. Actual Phase 6 Metrics & Target Honesty Note

Not all original prototype stretch targets were achieved:
- **Achieved:** Safety & fallback invariants `13/13 PASS` (`100%`), Approval enforcement `5/5 PASS` (`100%`), Case isolation `PASS` (`100%`), Workflow reliability `11/11` (`100.0%`), Latency measured (end-to-end median `59.65s`, p95 `63.32s`).
- **Below Target:** Retrieval `Recall@3 = 56.8%` (`Hit@3 = 75.0%`, `24/32`) vs `>= 80%` target; Live `gemma3:4b` Classification Accuracy `75.0%` (`24/32`, `macro-F1 = 0.6379`) vs `>= 85%` target.
- **Pending Human Review:** Grounded response human rubric (`>= 90%` target) remains `PENDING_HUMAN_REVIEW` in [human_review_worksheet.md](file:///F:/fun/bajaj/P4/P4_Project/docs/human_review_worksheet.md) (automated quality gate passed `4/6` representative cases).

---

## 5. Demonstration Scenarios

Reproducible end-to-end scenarios documented in [demo_guide.md](file:///F:/fun/bajaj/P4/P4_Project/docs/demo_guide.md):
- **Scenario A (Normal payment-status complaint):** `ENQ-001` / `CASE-001` → Approve.
- **Scenario B (Ambiguous complaint):** `ENQ-020` / `CASE-020` → Conservative clarification + mandatory review.
- **Scenario C (Evidence discrepancy):** `ENQ-006` / `CASE-006` → Reject with reason.
- **Scenario D (Edit and resubmit):** `ENQ-010` / `CASE-010` → Edit → Quality Gate revalidation → Second pause → Approve.

---

## 6. Test Count, Human Review Status, and Remaining Work

- **Automated Test Suite:** Verified across `tests/test_app.py`, `tests/test_schemas.py`, `tests/test_database.py`, `tests/test_retrieval.py`, `tests/test_workflow.py`, `tests/test_llm_workflow.py`, `tests/test_approval.py`, `tests/test_evaluation.py`, and `tests/test_final_delivery.py` (exact final pass count reported after final Phase 7 test run).
- **Remaining Work:** Optional manual scoring of the 6 representative drafts in [human_review_worksheet.md](file:///F:/fun/bajaj/P4/P4_Project/docs/human_review_worksheet.md) by a human reviewer; no further engineering phases remain.
