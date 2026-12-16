# Project 4 – System Architecture

## 1. System Overview

The **Agentic Financial Workflow** is an educational, single-operator, local Python prototype that processes fictional customer loan servicing enquiries through a bounded, deterministic-plus-LLM pipeline (`LangGraph`), enforcing evidence grounding, a deterministic quality gate, and mandatory human-in-the-loop approval before simulated finalization.

---

## 2. Layered Architecture

| Layer | Modules | Responsibility |
|---|---|---|
| **Presentation** | `app.py` | Streamlit operator dashboard (intake, loan preview, retrieval output, LLM analysis/draft, human review controls, audit trail, Phase 6 evaluation summary). |
| **Orchestration** | `workflow/state.py`, `workflow/nodes.py`, `workflow/graph.py`, `workflow/quality_gate.py` | LangGraph `StateGraph`, typed Pydantic state, conditional routing, bounded LLM calls, deterministic quality gate, and `interrupt()` / `Command(resume=...)` human approval. |
| **Retrieval** | `retrieval/loan_retriever.py`, `retrieval/knowledge_retriever.py` | Case-scoped SQLite loan lookup (`^CASE-\d{3,}$`) and deterministic IDF-weighted keyword FAQ/policy retrieval (top 3). |
| **Local LLM Service** | `llm/ollama_client.py`, `llm/prompts.py`, `llm/structured_output.py` | Sequential local Ollama calls (`gemma3:4b`, `num_ctx=4096`), injection-hardened prompts, strict JSON/Pydantic validation with `max_retries=1`. |
| **Schemas & Contracts** | `schemas/workflow_schemas.py` | Pydantic v2 models for input, loans, knowledge docs, node outputs, quality gate, and approval history. |
| **Persistence & Checkpointing** | `database/models.py`, `database/db.py`, `data/p4_workflow.db`, `data/p4_checkpoints.db` | SQLite tables (`synthetic_loans`, `workflow_runs`, `audit_events`) plus separate `SqliteSaver` checkpoint store keyed by `thread_id = workflow_run_id`. |
| **Evaluation** | `evaluation/` | Deterministic retrieval, live local LLM classification/grounding, 13 safety invariants, 11 workflow reliability scenarios, and report generation. |

---

## 3. LangGraph Workflow

```text
START ──▶ validate_input ──▶ retrieve_loan ──▶ retrieve_knowledge ──▶ classify_issue ──▶ analyse_case ──▶ draft_response
                                                                                                                  │
                                                                                                                  ▼
                                                 END ◀── finalize_workflow ◀──(approve/reject)── human_approval ◀── quality_gate
                                                              ▲                                        │                  ▲
                                                              │ (validation/retrieval/LLM/gate fail)   └─(edit_resubmit)──┘
                                                              └───────────────────────────────────────────────────────────┘
```

- **Phase 3 mode (`enable_llm=False`):** `validate_input → retrieve_loan → retrieve_knowledge → finalize_workflow → END`.
- **Phase 4 mode (`enable_llm=True, enable_approval=False`):** adds `classify_issue → analyse_case → draft_response → quality_gate → finalize_workflow`.
- **Phase 5 mode (`enable_approval=True`):** compiles with `SqliteSaver` and routes passed drafts to `human_approval` (`interrupt()`).

---

## 4. Retrieval Components

- **Loan Retriever (`retrieval/loan_retriever.py`):** Validates `case_id` against `^CASE-\d{3,}$` and executes parameterized SQL (`WHERE case_id = ?`). It never accepts customer message text.
- **Knowledge Retriever (`retrieval/knowledge_retriever.py`):** Loads and validates `data/knowledge_base/faq_policies.json` (`KnowledgeDocument` schema), normalizes tokens (lowercase, `[a-z0-9]+`, stop-word removal, lightweight plural normalization), computes smoothed IDF weights, ranks `(2.0 * title_hits + 1.0 * body_hits)` with optional category boost, and deterministically returns up to 3 documents with preserved `source_id`s.

---

## 5. Local LLM Integration

- Single local model: **`gemma3:4b`** via `ollama==0.6.5` (`OllamaClient`), configured via environment variables (`OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_NUM_CTX=4096`, `OLLAMA_TIMEOUT_SECONDS=120`).
- Cloud models (`:cloud` suffix) are explicitly rejected by `OllamaConfig`.
- `generate_structured_output` enforces `max_retries=1` for malformed JSON / Pydantic schema failures and raises typed errors (`OllamaUnavailableError`, `ModelUnavailableError`, `LLMTimeoutError`, `MalformedLLMOutputError`) without leaking stack traces or customer messages.

---

## 6. SQLite Storage, Checkpointing, and Audit Trail

- **Application Database (`data/p4_workflow.db`):**
  - `synthetic_loans`: 28 fictional loan records seeded idempotently via `scripts/seed_data.py`.
  - `workflow_runs`: run metadata, lifecycle state, `model_version`, `approval_status`, `approval_decision`, `reviewer_id`, `reviewer_comments`, `original_draft_text`, `edited_draft_text`, `approved_draft_text`, `approval_timestamp`, `quality_gate_result_json`, and `approval_history_json`.
  - `audit_events`: append-only chronological log linked by `run_id` (`WORKFLOW_STARTED`, `INPUT_VALIDATED`/`REJECTED`, `LOAN_RETRIEVAL_*`, `KNOWLEDGE_RETRIEVAL_*`, `ISSUE_CLASSIFIED`, `CASE_ANALYSED`, `RESPONSE_DRAFTED`, `QUALITY_GATE_*`, `APPROVAL_REQUESTED`, `APPROVAL_PAUSED`, `DRAFT_APPROVED`/`REJECTED`/`EDITED`, `EDITED_DRAFT_REVALIDATED`, `APPROVAL_RESUBMITTED`, `WORKFLOW_FINALIZED`, `APPROVAL_BYPASS_BLOCKED`).
- **Checkpoint Database (`data/p4_checkpoints.db`):** Dedicated `langgraph-checkpoint-sqlite` (`SqliteSaver`) store enabling pause/resume across Streamlit reruns and full application restarts without re-executing earlier LLM nodes.

---

## 7. Evaluation Framework

Located in `evaluation/` with outputs saved in `evaluation/results/phase6_metrics.json` and `evaluation/results/phase6_evaluation_report.md`, separating deterministic tests, mocked fault-injection reliability scenarios, live `gemma3:4b` benchmarks, and the unscored 1–5 human review rubric.
