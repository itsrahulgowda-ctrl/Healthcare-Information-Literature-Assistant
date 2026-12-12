# Healthcare Information Literature Assistant — Basic Agent + Reflection

An individual Agentic AI prototype for **health literacy**: retrieves explanations strictly from **approved public-health educational documents**, generates an initial grounded answer, critiques it via an **M4 Reviewer Agent** (reflection), and produces an improved response with explicit **source display**, **diagnosis/treatment escalation**, and **no personal medical data** enforcement.

> **Disclaimer:** A health-information learning assistant, **not** a diagnostic system. It must not diagnose or recommend treatment and directs personal medical concerns to qualified healthcare professionals.

## Architecture & Module Mapping

- **M3 RAG (`src/rag_retriever.py`)**: Indexes `data/approved_public_health_docs.csv` (`APPROVED` documents only) using TF-IDF + NumPy cosine similarity, with optional Gemini Embeddings (`gemini-embedding-001`) and FAISS vector search.
- **Privacy & Clinical Escalation Guardrails (`src/guardrails.py`)**:
  - **No Personal Medical Data (PHI/PII)**: Detects and redacts emails, phone numbers, SSNs, MRNs, DOBs, named identities, and personal clinical metrics before processing or logging.
  - **Escalation**: Flags diagnosis requests, treatment/dosage recommendations, and emergency red flags (`chest pain`, `stroke FAST signs`, `breathing emergency`, `crisis`) and directs users to qualified professionals or emergency services.
- **Basic Agent + Reflection (`src/agent_reflection.py`)**:
  - **Step 1 — Generate Draft**: Synthesizes an initial grounded explanation with `[DOC-XX]` citations.
  - **Step 2 — Critique (M4 Reviewer Agent)**: Evaluates grounding, non-diagnostic safety, health-literacy clarity, and privacy using structured JSON output (`gemini-3.8-flash`) or deterministic audit rules in offline mode.
  - **Step 3 — Improve**: Produces the refined answer resolving every critique point, plus formatted **Approved Sources Consulted** and an educational disclaimer.
- **M1 Human-in-the-Loop (`src/hitl.py`)**: Supports human review (`APPROVED`, `REVISED`, `ESCALATED`, `REJECTED`) restricted to Administrator accounts and logs privacy-safe audit metadata to `data/audit_log.csv` via `pandas`.
- **Authentication & Role Separation (`src/auth.py`)**:
  - **User Login & New User Sign-Up (`/login`, `/register`)**: Sign in with the synthetic demo Learner account (`learner` / `HealthDemo2026!`) or create a new Learner account via the **New User? Create Account** tab.
  - **Admin Login (`/admin-login` → `/admin`)**: Synthetic demo Admin account (`admin` / `AdminReview2026!`) unlocking the Admin Console, M1 Human-in-the-Loop sign-off controls, registered accounts view, and audit logs. (Override defaults via `DEMO_USER_PASSWORD`, `DEMO_ADMIN_PASSWORD`, and `AUTH_SECRET`.)
- **Orchestration (`src/workflow.py`)**: Uses `langgraph` `StateGraph` when installed (e.g., in Google Colab) and falls back cleanly to a pure-Python state pipeline locally.

## Project Structure

```text
healthcare-literature-assistant/
├── app.py                                           # Starlette ASGI web app (Vercel & Uvicorn entrypoint)
├── streamlit_app.py                                 # Optional Streamlit interactive UI
├── cli.py                                           # CLI & synthetic eval runner
├── requirements.txt                                 # Core + Vercel runtime dependencies
├── requirements-streamlit.txt                       # Optional local Streamlit UI dependencies
├── .env.example
├── data/
│   ├── approved_public_health_docs.csv              # 16 approved public-health educational docs
│   └── synthetic_eval_queries.csv                   # 11 synthetic evaluation scenarios
├── notebooks/
│   └── healthcare_literature_assistant_colab.ipynb  # Google Colab / Jupyter notebook
├── src/
│   ├── __init__.py
│   ├── auth.py
│   ├── schemas.py
│   ├── guardrails.py
│   ├── rag_retriever.py
│   ├── llm_client.py
│   ├── agent_reflection.py
│   ├── hitl.py
│   └── workflow.py
└── tests/
    └── test_assistant.py
```

## Quick Start

1. **Optional Gemini API Key** (works in Offline Deterministic Mode if omitted):
   ```powershell
   copy .env.example .env
   # Add GEMINI_API_KEY=... inside .env
   ```
2. **Run Automated Tests**:
   ```powershell
   python -m unittest discover -s tests -v
   ```
3. **Run Synthetic Evaluation Benchmark**:
   ```powershell
   python cli.py --eval
   ```
4. **Run Single Query in CLI (with optional `--hitl` gate)**:
   ```powershell
   python cli.py --query "What is the difference between systolic and diastolic blood pressure numbers?" --hitl
   ```
5. **Launch Web App (Vercel-compatible Starlette ASGI)**:
   ```powershell
   python -m uvicorn app:app --host 127.0.0.1 --port 8502
   ```
   *(Or deploy directly to Vercel — Vercel automatically detects `app = Starlette(...)` in `app.py`.)*
6. **Launch Optional Streamlit UI**:
   ```powershell
   python -m streamlit run streamlit_app.py
   ```
6. **Google Colab / Jupyter**:
   Open `notebooks/healthcare_literature_assistant_colab.ipynb` in Colab or JupyterLab.
