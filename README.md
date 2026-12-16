# Project 4 – Agentic Financial Workflow

An educational, locally run prototype demonstrating a bounded, human-supervised LangGraph workflow for simulated loan servicing enquiries and complaints.

> **Disclaimer:** This is a small educational prototype, **not** a production banking platform, financial product, or compliance system. All customer IDs (`28` loans), policy documents (`24`), and test enquiries (`32`) are 100% synthetic. No real customer data, external banking APIs, or consequential financial actions are implemented. **No AI draft can become approved without an explicit human reviewer decision.**

---

## Key Features (Phases 1–7 Complete)

- **Deterministic Foundation & Retrieval:** `Pydantic v2` data contracts, case-scoped `SQLite` synthetic loan lookup (`^CASE-\d{3,}$`), and IDF-weighted keyword FAQ/policy retrieval (top 3 with `source_id` traceability).
- **LangGraph Orchestration (`langgraph==1.3.3`):** `validate_input → retrieve_loan → retrieve_knowledge → classify_issue → analyse_case → draft_response → quality_gate → human_approval → finalize_workflow`.
- **Sequential Local LLM (`Ollama gemma3:4b`, `num_ctx=4096`):** Injection-hardened prompts, bounded JSON schema validation (`max_retries=1`), and explicit error handling (`OllamaUnavailableError`, `ModelUnavailableError`, `LLMTimeoutError`, `MalformedLLMOutputError`).
- **Deterministic Quality Gate & Anti-Bypass Controls:** Rejects fabricated `source_id`s, unverified payment confirmations, prohibited financial actions, and state-tampered approvals.
- **Human-in-the-Loop Interrupt & Checkpointing:** Native LangGraph `interrupt()` + `Command(resume=...)` backed by `SqliteSaver` (`data/p4_checkpoints.db`), supporting **Approve**, **Reject** (with reason), and **Edit and resubmit** (re-validates through `quality_gate` and preserves `original_draft_text`).
- **Audit Trail & Phase 6 Evaluation:** Chronological SQLite `audit_events`, evaluation runner (`evaluation/run_evaluation.py`), and Streamlit evaluation summary dashboard.

---

## Documentation Index (`docs/`)

- [System Architecture](file:///F:/fun/bajaj/P4/P4_Project/docs/system_architecture.md)
- [Data Flow Specification](file:///F:/fun/bajaj/P4/P4_Project/docs/data_flow.md)
- [Security Controls & Prototype Limitations](file:///F:/fun/bajaj/P4/P4_Project/docs/security_and_limitations.md)
- [Final Demonstration Guide (Scenarios A–D)](file:///F:/fun/bajaj/P4/P4_Project/docs/demo_guide.md)
- [Phase 6 Evaluation Summary](file:///F:/fun/bajaj/P4/P4_Project/docs/evaluation_summary.md)
- [Human Review Worksheet (1–5 Rubric)](file:///F:/fun/bajaj/P4/P4_Project/docs/human_review_worksheet.md)
- [Final Technical Report](file:///F:/fun/bajaj/P4/P4_Project/docs/Project_4_Final_Technical_Report.md)
- [Final Project Status Report](file:///F:/fun/bajaj/P4/P4_Project/docs/FINAL_PROJECT_STATUS.md)

---

## Repository Structure

```text
P4_Project/
├── .env.example                        # Local Ollama config placeholders (no secrets)
├── .gitignore                          # Excludes .venv, caches, .env, *.db, logs
├── README.md
├── requirements.txt                    # Pinned Python 3.11 dependencies
├── app.py                              # Streamlit operator & human-review UI
├── data/
│   ├── synthetic_loans.json            # 28 fictional synthetic loans (CASE-001..CASE-028)
│   ├── test_enquiries.json             # 32 labelled synthetic enquiries (ENQ-001..ENQ-032)
│   └── knowledge_base/faq_policies.json # 24 fictional FAQ/policy documents
├── database/                           # SQLite models, migrations, loan & audit persistence
├── retrieval/                          # Case-scoped loan retriever & keyword KB retriever
├── llm/                                # Ollama client, injection-hardened prompts, JSON retry
├── schemas/                            # Pydantic v2 contracts
├── workflow/                           # LangGraph state, nodes, quality gate, interrupt/resume
├── evaluation/                         # Phase 6 metrics, evaluators & generated results/
├── docs/                               # Phase 7 architecture, guides, reports & worksheet
├── references/                         # Original Source Brief & Architecture V1.0 PDFs
├── scripts/seed_data.py                # Idempotent SQLite initialization & seeding CLI
└── tests/                              # Automated Phase 1–7 pytest suite
```

---

## Quick Start (Python 3.11)

```powershell
# 1. Create and activate isolated Python 3.11 environment (if not already present)
C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt

# 3. Initialize and idempotently seed SQLite
.\.venv\Scripts\python.exe scripts\seed_data.py

# 4. Launch Streamlit application
.\.venv\Scripts\streamlit.exe run app.py

# 5. Run complete automated test suite (mocked Ollama)
.\.venv\Scripts\python.exe -m pytest -v tests
```
