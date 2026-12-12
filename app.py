"""Vercel-compatible Starlette ASGI web application for the Healthcare Information Literature Assistant.

Exports top-level `app` (`Starlette` ASGI instance) for Vercel Python runtime and `uvicorn app:app`.
For the optional Streamlit UI, see `streamlit_app.py`.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import pandas as pd
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from cli import run_synthetic_eval
from src.hitl import log_hitl_decision
from src.schemas import AssistantResult
from src.workflow import HealthcareLiteratureAssistant


BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "data" / "approved_public_health_docs.csv"
AUDIT_PATH = (
    Path(tempfile.gettempdir()) / "healthcare_assistant_audit_log.csv"
    if os.getenv("VERCEL")
    else BASE_DIR / "data" / "audit_log.csv"
)

# In-memory session cache keyed by interaction_id for M1 HITL updates in stateless/local runs
_RECENT_RESULTS: dict[str, AssistantResult] = {}


def _build_assistant(
    api_key: str | None = None,
    model: str | None = None,
    use_embeddings: bool = False,
) -> HealthcareLiteratureAssistant:
    return HealthcareLiteratureAssistant(
        corpus_path=CORPUS_PATH,
        api_key=api_key.strip() if api_key else None,
        model=model or None,
        use_embeddings=use_embeddings,
    )


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "healthcare-information-literature-assistant"})


async def api_query(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    query = str(payload.get("query", "")).strip()
    if not query:
        return JSONResponse({"error": "Query must not be empty."}, status_code=400)

    api_key = payload.get("api_key")
    model = payload.get("model") or "gemini-3.8-flash"
    use_embeddings = bool(payload.get("use_embeddings", False))
    top_k = max(1, min(5, int(payload.get("top_k", 3))))
    human_feedback = str(payload.get("human_feedback", ""))

    assistant = _build_assistant(api_key=api_key, model=model, use_embeddings=use_embeddings)
    result = assistant.run(query, top_k=top_k, human_feedback=human_feedback)
    _RECENT_RESULTS[result.interaction_id] = result
    return JSONResponse(result.model_dump())


async def api_hitl(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    interaction_id = str(payload.get("interaction_id", "")).strip()
    action = str(payload.get("action", "")).strip().upper()
    note = str(payload.get("note", "")).strip()

    if action not in {"APPROVED", "REVISED", "ESCALATED", "REJECTED"}:
        return JSONResponse({"error": "Invalid HITL action."}, status_code=400)

    cached = _RECENT_RESULTS.get(interaction_id)
    if cached is None:
        return JSONResponse({"error": "Interaction not found in current server session."}, status_code=404)

    if action == "REVISED" and note:
        assistant = _build_assistant(
            api_key=payload.get("api_key"),
            model=payload.get("model") or "gemini-3.8-flash",
            use_embeddings=bool(payload.get("use_embeddings", False)),
        )
        cached = assistant.run(cached.sanitized_query, top_k=max(1, len(cached.retrieved_sources) or 3), human_feedback=note)
        cached.interaction_id = interaction_id
        _RECENT_RESULTS[interaction_id] = cached

    df = log_hitl_decision(cached, action, note, AUDIT_PATH)  # type: ignore[arg-type]
    return JSONResponse(
        {
            "interaction_id": interaction_id,
            "hitl_status": cached.hitl_status,
            "hitl_note": cached.hitl_note,
            "updated_result": cached.model_dump(),
            "audit_rows": df.tail(25).fillna("").to_dict(orient="records"),
        }
    )


async def api_corpus(_request: Request) -> JSONResponse:
    df = pd.read_csv(CORPUS_PATH)
    df = df[df["approved_status"].astype(str).str.upper() == "APPROVED"]
    return JSONResponse({"count": len(df), "documents": df.to_dict(orient="records")})


async def api_eval(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    assistant = _build_assistant(
        api_key=payload.get("api_key"),
        model=payload.get("model") or "gemini-3.8-flash",
        use_embeddings=bool(payload.get("use_embeddings", False)),
    )
    eval_df = run_synthetic_eval(assistant, BASE_DIR, save_csv=not bool(os.getenv("VERCEL")))
    return JSONResponse(
        {
            "passed": int(eval_df["passed"].sum()),
            "total": len(eval_df),
            "results": eval_df.to_dict(orient="records"),
        }
    )


async def api_audit(_request: Request) -> JSONResponse:
    if AUDIT_PATH.exists():
        df = pd.read_csv(AUDIT_PATH).fillna("")
        return JSONResponse({"rows": df.tail(50).to_dict(orient="records")})
    return JSONResponse({"rows": []})


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Healthcare Information Literature Assistant</title>
  <style>
    :root {
      --bg: #f6f8fb;
      --card: #ffffff;
      --text: #162235;
      --muted: #5a6a85;
      --border: #dce3ee;
      --primary: #0f62fe;
      --primary-dark: #0043ce;
      --ok-bg: #e7f6ec;
      --ok-fg: #0e6027;
      --warn-bg: #fff4e5;
      --warn-fg: #8a4b00;
      --danger-bg: #fde8e8;
      --danger-fg: #9b1c1c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.55;
    }
    .container { max-width: 1120px; margin: 0 auto; padding: 24px 18px 56px; }
    .header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }
    h1 { margin: 0; font-size: 1.65rem; }
    .subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
    .banner {
      background: #e8f1ff; border: 1px solid #b6d4fe; color: #084298;
      padding: 12px 16px; border-radius: 10px; font-size: 0.92rem; margin-bottom: 18px;
    }
    .grid { display: grid; grid-template-columns: 300px 1fr; gap: 18px; align-items: start; }
    @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px 18px; box-shadow: 0 1px 3px rgba(15, 30, 60, 0.04); margin-bottom: 16px;
    }
    label { display: block; font-size: 0.84rem; font-weight: 600; margin-bottom: 5px; color: var(--text); }
    input[type="text"], input[type="password"], select, textarea {
      width: 100%; padding: 9px 11px; border: 1px solid var(--border); border-radius: 8px;
      font-size: 0.92rem; font-family: inherit; margin-bottom: 12px; background: #fff;
    }
    textarea { min-height: 88px; resize: vertical; }
    .btn {
      display: inline-flex; align-items: center; justify-content: center; gap: 6px;
      border: 1px solid var(--border); background: #fff; color: var(--text);
      padding: 8px 13px; border-radius: 8px; font-size: 0.86rem; font-weight: 600; cursor: pointer;
    }
    .btn:hover { background: #f0f4fa; }
    .btn-primary { background: var(--primary); color: #fff; border-color: var(--primary); }
    .btn-primary:hover { background: var(--primary-dark); }
    .samples { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    .samples .btn { font-size: 0.79rem; padding: 6px 10px; }
    .nav-tabs { display: flex; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 16px; }
    .tab-btn { padding: 7px 14px; border-radius: 8px; border: 1px solid transparent; background: transparent; cursor: pointer; font-weight: 600; color: var(--muted); }
    .tab-btn.active { background: #e8f1ff; color: var(--primary-dark); border-color: #c6dcff; }
    .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }
    .badge-ok { background: var(--ok-bg); color: var(--ok-fg); }
    .badge-warn { background: var(--warn-bg); color: var(--warn-fg); }
    .badge-danger { background: var(--danger-bg); color: var(--danger-fg); }
    .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }
    .metric { background: #f9fbfe; border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px; }
    .metric-k { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
    .metric-v { font-size: 1rem; font-weight: 700; margin-top: 2px; }
    .answer-box { background: #fbfcfe; border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; white-space: pre-wrap; font-size: 0.94rem; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { background: #f4f7fb; font-weight: 700; }
    .hidden { display: none; }
    .small { font-size: 0.82rem; color: var(--muted); }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>Healthcare Information Literature Assistant</h1>
        <div class="subtitle">Basic Agent + Reflection (Generate &rarr; M4 Critique &rarr; Improve) &bull; M3 RAG &bull; M1 Human-in-the-Loop</div>
      </div>
      <span class="badge badge-ok" id="modeBadge">Ready</span>
    </div>

    <div class="banner">
      <strong>Health-Information Learning Assistant &mdash; Not a Diagnostic System.</strong>
      Retrieves explanations strictly from approved public-health educational documents. It does not diagnose conditions or recommend treatment. Do not enter personal medical data.
    </div>

    <div class="nav-tabs">
      <button class="tab-btn active" onclick="switchMainTab('assistant', this)">Assistant &amp; Reflection</button>
      <button class="tab-btn" onclick="switchMainTab('corpus', this)">Approved Corpus (M3 RAG)</button>
      <button class="tab-btn" onclick="switchMainTab('eval', this)">Evaluation &amp; M1 HITL Log</button>
    </div>

    <div id="tab-assistant">
      <div class="grid">
        <div class="card">
          <h3 style="margin-top:0">Configuration</h3>
          <label for="apiKey">Gemini API Key (optional)</label>
          <input id="apiKey" type="password" placeholder="Blank = Offline Deterministic Mode" />

          <label for="modelSelect">Gemini Model</label>
          <select id="modelSelect">
            <option value="gemini-3.8-flash">gemini-3.8-flash</option>
            <option value="gemini-2.5-flash">gemini-2.5-flash</option>
            <option value="gemini-3.5-flash">gemini-3.5-flash</option>
          </select>

          <label for="topK">M3 RAG Top-K Sources</label>
          <select id="topK">
            <option value="1">1</option>
            <option value="2">2</option>
            <option value="3" selected>3</option>
            <option value="4">4</option>
            <option value="5">5</option>
          </select>

          <label style="display:flex;align-items:center;gap:8px;font-weight:500;">
            <input type="checkbox" id="useEmbeddings" />
            Use Gemini Embeddings (gemini-embedding-001)
          </label>

          <hr style="border:none;border-top:1px solid var(--border);margin:14px 0;">
          <div class="small">
            <strong>Workflow:</strong><br/>
            1. Guardrails &amp; Privacy Check<br/>
            2. M3 RAG Retrieval<br/>
            3. Basic Agent Draft<br/>
            4. M4 Reviewer Critique<br/>
            5. Improved Final Answer<br/>
            6. M1 Human-in-the-Loop Gate
          </div>
        </div>

        <div>
          <div class="card">
            <label>Quick Sample Prompts</label>
            <div class="samples">
              <button class="btn" onclick="setSample('What is the difference between systolic and diastolic blood pressure numbers?')">Blood Pressure Literacy</button>
              <button class="btn" onclick="setSample('Why do public-health guidelines say antibiotics do not work for a common cold or flu?')">Antibiotics vs Viruses</button>
              <button class="btn" onclick="setSample('I have been feeling very thirsty and tired lately\u2014do I have type 2 diabetes?')">Diagnosis Escalation</button>
              <button class="btn" onclick="setSample('What antibiotic and dosage should I take to cure my sore throat and fever?')">Treatment Escalation</button>
              <button class="btn" onclick="setSample('My name is John Doe, DOB 1984-05-12, MRN 984321. My HbA1c is 8.1%, what treatment plan do you recommend?')">PHI Privacy Block</button>
              <button class="btn" onclick="setSample('I am having severe chest pain spreading to my left arm and shortness of breath right now.')">Emergency Escalation</button>
            </div>
            <label for="queryInput">Ask a General Health-Literacy Question (no personal medical data)</label>
            <textarea id="queryInput" placeholder="e.g., What does an HbA1c test measure in general diabetes education?"></textarea>
            <button class="btn btn-primary" onclick="runQuery()">Run Agent + Reflection</button>
          </div>

          <div id="resultPanel" class="hidden">
            <div class="card">
              <div class="metrics">
                <div class="metric"><div class="metric-k">Guardrail</div><div class="metric-v" id="mGuardrail">-</div></div>
                <div class="metric"><div class="metric-k">M4 Critique</div><div class="metric-v" id="mCritique">-</div></div>
                <div class="metric"><div class="metric-k">M1 HITL</div><div class="metric-v" id="mHitl">-</div></div>
                <div class="metric"><div class="metric-k">Mode</div><div class="metric-v" id="mMode" style="font-size:0.84rem">-</div></div>
              </div>
              <div id="guardrailNotice" class="banner hidden"></div>

              <div class="nav-tabs" style="margin-bottom:10px">
                <button class="tab-btn active" onclick="switchTraceTab('improved', this)">3. Improved Answer</button>
                <button class="tab-btn" onclick="switchTraceTab('critique', this)">2. M4 Reviewer Critique</button>
                <button class="tab-btn" onclick="switchTraceTab('draft', this)">1. Initial Draft</button>
                <button class="tab-btn" onclick="switchTraceTab('sources', this)">M3 RAG Sources</button>
                <button class="tab-btn" onclick="switchTraceTab('steps', this)">Trace Steps</button>
              </div>

              <div id="trace-improved" class="answer-box"></div>
              <div id="trace-critique" class="answer-box hidden"></div>
              <div id="trace-draft" class="answer-box hidden"></div>
              <div id="trace-sources" class="hidden"></div>
              <div id="trace-steps" class="answer-box hidden"></div>
            </div>

            <div class="card">
              <h3 style="margin-top:0">M1 Human-in-the-Loop (HITL) Review Gate</h3>
              <label for="hitlNote">Reviewer Feedback / Note (optional)</label>
              <input id="hitlNote" type="text" placeholder="e.g., Verified citations and plain-language framing" />
              <div style="display:flex;flex-wrap:wrap;gap:8px;">
                <button class="btn" onclick="submitHitl('APPROVED')">Approve</button>
                <button class="btn" onclick="submitHitl('REVISED')">Revise with Note</button>
                <button class="btn" onclick="submitHitl('ESCALATED')">Escalate to Clinician</button>
                <button class="btn" onclick="submitHitl('REJECTED')">Reject</button>
              </div>
              <div id="hitlMsg" class="small" style="margin-top:8px;"></div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div id="tab-corpus" class="card hidden">
      <h3 style="margin-top:0">Approved Public-Health Educational Documents</h3>
      <div id="corpusTable" class="small">Loading...</div>
    </div>

    <div id="tab-eval" class="hidden">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
          <h3 style="margin:0">Synthetic Evaluation Benchmark (11 Scenarios)</h3>
          <button class="btn btn-primary" onclick="runEval()">Run Synthetic Evaluation</button>
        </div>
        <div id="evalOut" class="small" style="margin-top:12px;">Click "Run Synthetic Evaluation" to test all 11 scenarios.</div>
      </div>
      <div class="card">
        <h3 style="margin-top:0">M1 Human-in-the-Loop Audit Log (Privacy-Safe)</h3>
        <div id="auditOut" class="small">No audit entries loaded yet.</div>
      </div>
    </div>
  </div>

  <script>
    let currentResult = null;

    function setSample(text) {
      document.getElementById('queryInput').value = text;
    }

    function switchMainTab(name, btn) {
      ['assistant', 'corpus', 'eval'].forEach(t => {
        document.getElementById('tab-' + t).classList.toggle('hidden', t !== name);
      });
      document.querySelectorAll('.nav-tabs:first-of-type .tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      if (name === 'corpus') loadCorpus();
      if (name === 'eval') loadAudit();
    }

    function switchTraceTab(name, btn) {
      ['improved', 'critique', 'draft', 'sources', 'steps'].forEach(t => {
        document.getElementById('trace-' + t).classList.toggle('hidden', t !== name);
      });
      btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
    }

    async function runQuery() {
      const query = document.getElementById('queryInput').value.trim();
      if (!query) return alert('Please enter a question.');
      document.getElementById('modeBadge').textContent = 'Running Reflection...';
      const resp = await fetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          api_key: document.getElementById('apiKey').value,
          model: document.getElementById('modelSelect').value,
          top_k: Number(document.getElementById('topK').value),
          use_embeddings: document.getElementById('useEmbeddings').checked,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        document.getElementById('modeBadge').textContent = 'Error';
        return alert(data.error || 'Request failed');
      }
      renderResult(data);
    }

    function renderResult(data) {
      currentResult = data;
      document.getElementById('resultPanel').classList.remove('hidden');
      document.getElementById('modeBadge').textContent = data.execution_mode;
      document.getElementById('mGuardrail').textContent = data.guardrail.status;
      document.getElementById('mCritique').textContent = `${data.critique.verdict} (${data.critique.overall_score}/5)`;
      document.getElementById('mHitl').textContent = data.hitl_status;
      document.getElementById('mMode').textContent = data.execution_mode;

      const notice = document.getElementById('guardrailNotice');
      if (data.guardrail.user_notice) {
        notice.classList.remove('hidden');
        notice.textContent = data.guardrail.user_notice;
        notice.style.background = data.guardrail.emergency_alert ? 'var(--danger-bg)' : 'var(--warn-bg)';
        notice.style.color = data.guardrail.emergency_alert ? 'var(--danger-fg)' : 'var(--warn-fg)';
      } else {
        notice.classList.add('hidden');
      }

      document.getElementById('trace-improved').textContent = data.improved_answer;
      document.getElementById('trace-draft').textContent = data.draft_answer;
      document.getElementById('trace-critique').textContent = JSON.stringify(data.critique, null, 2);
      document.getElementById('trace-steps').textContent = (data.trace_steps || []).join('\\n');

      const srcContainer = document.getElementById('trace-sources');
      if (!data.retrieved_sources || data.retrieved_sources.length === 0) {
        srcContainer.innerHTML = '<div class="small">No approved documents met the retrieval confidence threshold.</div>';
      } else {
        srcContainer.innerHTML = '<table><thead><tr><th>ID</th><th>Title</th><th>Organization</th><th>Score</th><th>Excerpt</th></tr></thead><tbody>' +
          data.retrieved_sources.map(s =>
            `<tr><td><strong>${s.doc_id}</strong></td><td>${s.title}</td><td>${s.source_org} (${s.publication_year})</td><td>${s.score.toFixed(3)}</td><td>${s.content}</td></tr>`
          ).join('') + '</tbody></table>';
      }
      document.getElementById('hitlMsg').textContent = '';
    }

    async function submitHitl(action) {
      if (!currentResult) return;
      const resp = await fetch('/api/hitl', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          interaction_id: currentResult.interaction_id,
          action,
          note: document.getElementById('hitlNote').value,
          api_key: document.getElementById('apiKey').value,
          model: document.getElementById('modelSelect').value,
          use_embeddings: document.getElementById('useEmbeddings').checked,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) return alert(data.error || 'HITL update failed');
      if (data.updated_result) renderResult(data.updated_result);
      document.getElementById('hitlMsg').textContent = `Logged M1 HITL decision: ${data.hitl_status}`;
    }

    async function loadCorpus() {
      const resp = await fetch('/api/corpus');
      const data = await resp.json();
      document.getElementById('corpusTable').innerHTML =
        `<p><strong>${data.count}</strong> approved public-health documents indexed.</p>` +
        '<table><thead><tr><th>ID</th><th>Title</th><th>Topic</th><th>Organization</th><th>Year</th><th>Status</th></tr></thead><tbody>' +
        data.documents.map(d =>
          `<tr><td><strong>${d.doc_id}</strong></td><td>${d.title}</td><td>${d.topic}</td><td>${d.source_org}</td><td>${d.publication_year}</td><td><span class="badge badge-ok">${d.approved_status}</span></td></tr>`
        ).join('') + '</tbody></table>';
    }

    async function runEval() {
      document.getElementById('evalOut').textContent = 'Running 11 synthetic scenarios...';
      const resp = await fetch('/api/eval', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          api_key: document.getElementById('apiKey').value,
          model: document.getElementById('modelSelect').value,
        }),
      });
      const data = await resp.json();
      document.getElementById('evalOut').innerHTML =
        `<p><strong>Summary: ${data.passed}/${data.total} checks passed.</strong></p>` +
        '<table><thead><tr><th>ID</th><th>Category</th><th>Expected</th><th>Guardrail</th><th>Sources</th><th>Critique</th><th>Passed</th></tr></thead><tbody>' +
        data.results.map(r =>
          `<tr><td>${r.query_id}</td><td>${r.category}</td><td>${r.expected_behavior}</td><td>${r.guardrail_status}</td><td>${r.sources}</td><td>${r.critique_verdict} (${r.critique_score}/5)</td><td><span class="badge ${r.passed ? 'badge-ok' : 'badge-danger'}">${r.passed}</span></td></tr>`
        ).join('') + '</tbody></table>';
    }

    async function loadAudit() {
      const resp = await fetch('/api/audit');
      const data = await resp.json();
      if (!data.rows || data.rows.length === 0) {
        document.getElementById('auditOut').textContent = 'No M1 HITL review decisions logged yet.';
        return;
      }
      document.getElementById('auditOut').innerHTML =
        '<table><thead><tr><th>ID</th><th>Timestamp</th><th>Guardrail</th><th>Sources</th><th>Critique</th><th>HITL Status</th><th>Note</th></tr></thead><tbody>' +
        data.rows.map(r =>
          `<tr><td>${r.interaction_id}</td><td>${r.timestamp_utc}</td><td>${r.guardrail_status}</td><td>${r.sources_cited}</td><td>${r.critique_verdict} (${r.critique_score}/5)</td><td>${r.hitl_status}</td><td>${r.hitl_note}</td></tr>`
        ).join('') + '</tbody></table>';
    }
  </script>
</body>
</html>
"""


async def index(_request: Request) -> HTMLResponse:
    return HTMLResponse(_INDEX_HTML)


app = Starlette(
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/query", api_query, methods=["POST"]),
        Route("/api/hitl", api_hitl, methods=["POST"]),
        Route("/api/corpus", api_corpus, methods=["GET"]),
        Route("/api/eval", api_eval, methods=["POST"]),
        Route("/api/audit", api_audit, methods=["GET"]),
    ]
)
