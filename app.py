"""Vercel-compatible Starlette ASGI web application with User Login and Admin Login.

Exports top-level `app` (`Starlette` ASGI instance) for Vercel Python runtime and `uvicorn app:app`.
For the optional Streamlit UI, see `streamlit_app.py`.
"""

from __future__ import annotations

import html
import os
from pathlib import Path
import tempfile

import pandas as pd
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.routing import Route

from cli import run_synthetic_eval
from src.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    SessionUser,
    authenticate_user,
    create_session_token,
    list_safe_users,
    register_user,
    verify_session_token,
)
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

_RECENT_RESULTS: dict[str, AssistantResult] = {}


def _get_session(request: Request) -> SessionUser | None:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return verify_session_token(token)


def _set_session_cookie(response: JSONResponse, session: SessionUser) -> None:
    token = create_session_token(session)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=bool(os.getenv("VERCEL")),
        path="/",
    )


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


async def api_me(request: Request) -> JSONResponse:
    session = _get_session(request)
    if session is None:
        return JSONResponse({"authenticated": False}, status_code=401)
    return JSONResponse(
        {
            "authenticated": True,
            "username": session.username,
            "display_name": session.display_name,
            "role": session.role,
        }
    )


async def api_login(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    username = str(payload.get("username", ""))
    password = str(payload.get("password", ""))
    session, err = authenticate_user(username, password, required_role=None)
    if session is None:
        return JSONResponse({"error": err}, status_code=401)

    resp = JSONResponse(
        {
            "ok": True,
            "username": session.username,
            "display_name": session.display_name,
            "role": session.role,
            "redirect_to": "/admin" if session.role == "admin" else "/",
        }
    )
    _set_session_cookie(resp, session)
    return resp


async def api_admin_login(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    username = str(payload.get("username", ""))
    password = str(payload.get("password", ""))
    session, err = authenticate_user(username, password, required_role="admin")
    if session is None:
        status_code = 403 if "privileges" in err.lower() else 401
        return JSONResponse({"error": err}, status_code=status_code)

    resp = JSONResponse(
        {
            "ok": True,
            "username": session.username,
            "display_name": session.display_name,
            "role": session.role,
            "redirect_to": "/admin",
        }
    )
    _set_session_cookie(resp, session)
    return resp


async def api_register(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    username = str(payload.get("username", ""))
    display_name = str(payload.get("display_name", ""))
    password = str(payload.get("password", ""))
    confirm_password = str(payload.get("confirm_password", ""))

    if confirm_password and password != confirm_password:
        return JSONResponse({"error": "Passwords do not match."}, status_code=400)

    session, err = register_user(username=username, display_name=display_name, password=password)
    if session is None:
        return JSONResponse({"error": err}, status_code=400)

    resp = JSONResponse(
        {
            "ok": True,
            "username": session.username,
            "display_name": session.display_name,
            "role": session.role,
            "redirect_to": "/",
        },
        status_code=201,
    )
    _set_session_cookie(resp, session)
    return resp


async def api_admin_users(request: Request) -> JSONResponse:
    session = _get_session(request)
    if session is None:
        return JSONResponse({"error": "Authentication required."}, status_code=401)
    if session.role != "admin":
        return JSONResponse({"error": "Admin privileges required."}, status_code=403)
    return JSONResponse({"users": list_safe_users()})


async def api_logout(_request: Request) -> JSONResponse:
    resp = JSONResponse({"ok": True, "redirect_to": "/login"})
    resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return resp


async def api_query(request: Request) -> JSONResponse:
    session = _get_session(request)
    if session is None:
        return JSONResponse({"error": "Authentication required."}, status_code=401)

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
    session = _get_session(request)
    if session is None:
        return JSONResponse({"error": "Authentication required."}, status_code=401)
    if session.role != "admin":
        return JSONResponse({"error": "Admin privileges required for M1 HITL sign-off."}, status_code=403)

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
        cached = assistant.run(
            cached.sanitized_query,
            top_k=max(1, len(cached.retrieved_sources) or 3),
            human_feedback=note,
        )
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


async def api_corpus(request: Request) -> JSONResponse:
    session = _get_session(request)
    if session is None:
        return JSONResponse({"error": "Authentication required."}, status_code=401)

    df = pd.read_csv(CORPUS_PATH)
    df = df[df["approved_status"].astype(str).str.upper() == "APPROVED"]
    return JSONResponse({"count": len(df), "documents": df.to_dict(orient="records")})


async def api_eval(request: Request) -> JSONResponse:
    session = _get_session(request)
    if session is None:
        return JSONResponse({"error": "Authentication required."}, status_code=401)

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


async def api_audit(request: Request) -> JSONResponse:
    session = _get_session(request)
    if session is None:
        return JSONResponse({"error": "Authentication required."}, status_code=401)
    if session.role != "admin":
        return JSONResponse({"error": "Admin privileges required to view M1 HITL audit log."}, status_code=403)

    rows = []
    if AUDIT_PATH.exists():
        df = pd.read_csv(AUDIT_PATH).fillna("")
        rows = df.tail(50).to_dict(orient="records")

    pending = [
        {
            "interaction_id": r.interaction_id,
            "guardrail_status": r.guardrail.status,
            "escalation_required": r.guardrail.escalation_required,
            "critique_verdict": r.critique.verdict,
            "critique_score": r.critique.overall_score,
            "hitl_status": r.hitl_status,
            "sources": ";".join(s.doc_id for s in r.retrieved_sources),
            "sanitized_query": r.sanitized_query,
        }
        for r in reversed(list(_RECENT_RESULTS.values()))
    ]
    return JSONResponse({"rows": rows, "session_queue": pending[:25]})


def _render_login_page(is_admin: bool, default_tab: str = "signin") -> str:
    title = "Admin & M1 Reviewer Login" if is_admin else "Learner Login & Registration"
    badge = "ADMIN PORTAL" if is_admin else "HEALTH LITERACY PORTAL"
    subtitle = (
        "Restricted to authorized Health-Educator / M1 Reviewer administrators."
        if is_admin
        else "Sign in or create a new learner account to access the Health Literature Assistant."
    )
    endpoint = "/api/admin-login" if is_admin else "/api/login"
    switch_href = "/login" if is_admin else "/admin-login"
    switch_text = "&larr; Back to Learner Login" if is_admin else "Administrator / Reviewer? Go to Admin Login &rarr;"
    header_bg = "linear-gradient(135deg, #1e293b 0%, #0f172a 100%)" if is_admin else "linear-gradient(135deg, #0f62fe 0%, #0043ce 100%)"
    btn_bg = "#1e293b" if is_admin else "#0f62fe"
    btn_hover = "#0f172a" if is_admin else "#0043ce"

    show_demo_hint = (
        not os.getenv("DEMO_ADMIN_PASSWORD")
        if is_admin
        else not os.getenv("DEMO_USER_PASSWORD")
    )
    if show_demo_hint:
        demo_user = "admin" if is_admin else "learner"
        demo_pass = "AdminReview2026!" if is_admin else "HealthDemo2026!"
        demo_box = f"""
        <div class="demo-box">
          <div><strong>Synthetic Demo Account</strong> (no private/patient data):</div>
          <div class="mono">Username: <code>{demo_user}</code> &nbsp;|&nbsp; Password: <code>{demo_pass}</code></div>
          <button type="button" class="btn-secondary" onclick="fillDemo('{demo_user}', '{demo_pass}')">Fill Synthetic Demo Credentials</button>
        </div>
        """
    else:
        demo_box = ""

    signin_active = "active" if (is_admin or default_tab != "register") else ""
    reg_active = "active" if (not is_admin and default_tab == "register") else ""
    signin_hidden = "hidden" if (not is_admin and default_tab == "register") else ""
    reg_hidden = "" if (not is_admin and default_tab == "register") else "hidden"

    auth_tabs = (
        ""
        if is_admin
        else f"""
      <div class="auth-tabs">
        <button type="button" id="tabBtnSignIn" class="auth-tab {signin_active}" onclick="showAuthTab('signin')">Sign In</button>
        <button type="button" id="tabBtnRegister" class="auth-tab {reg_active}" onclick="showAuthTab('register')">New User? Create Account</button>
      </div>
        """
    )

    register_form = (
        ""
        if is_admin
        else f"""
      <form id="registerForm" class="{reg_hidden}">
        <label for="regDisplayName">Display Name</label>
        <input id="regDisplayName" name="display_name" type="text" placeholder="e.g., Alex Learner" required />
        <label for="regUsername">Choose Username (3-24 chars: a-z, 0-9, ., _, -)</label>
        <input id="regUsername" name="username" type="text" autocomplete="username" placeholder="e.g., alex.learner" required />
        <label for="regPassword">Password (min 8 characters)</label>
        <input id="regPassword" name="password" type="password" autocomplete="new-password" required />
        <label for="regConfirm">Confirm Password</label>
        <input id="regConfirm" name="confirm_password" type="password" autocomplete="new-password" required />
        <div class="small-note">Synthetic/educational accounts only &mdash; do not use private or institutional credentials.</div>
        <button class="btn-primary" type="submit">Create Learner Account</button>
      </form>
        """
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title} - Healthcare Information Literature Assistant</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
      padding: 20px; background: #f3f6fb; color: #162235;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    .card {{
      width: 100%; max-width: 460px; background: #fff; border: 1px solid #dce3ee;
      border-radius: 14px; overflow: hidden; box-shadow: 0 10px 30px rgba(15, 30, 60, 0.08);
    }}
    .card-top {{
      background: {header_bg}; color: #fff; padding: 22px 24px;
    }}
    .pill {{
      display: inline-block; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em;
      background: rgba(255,255,255,0.18); padding: 3px 9px; border-radius: 999px; margin-bottom: 8px;
    }}
    .card-top h1 {{ margin: 0; font-size: 1.35rem; }}
    .card-top p {{ margin: 6px 0 0; font-size: 0.87rem; opacity: 0.9; }}
    .card-body {{ padding: 22px 24px; }}
    .notice {{
      background: #eef5ff; border: 1px solid #c6dcff; color: #084298;
      border-radius: 8px; padding: 9px 12px; font-size: 0.81rem; margin-bottom: 14px;
    }}
    .auth-tabs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 16px; }}
    .auth-tab {{
      padding: 8px 10px; border-radius: 8px; border: 1px solid #cdd7e6; background: #f8fafc;
      color: #475569; font-size: 0.85rem; font-weight: 600; cursor: pointer;
    }}
    .auth-tab.active {{ background: #e8f1ff; color: #0043ce; border-color: #9dc0ff; }}
    label {{ display: block; font-size: 0.84rem; font-weight: 600; margin-bottom: 5px; }}
    input {{
      width: 100%; padding: 10px 12px; border: 1px solid #cdd7e6; border-radius: 8px;
      font-size: 0.94rem; margin-bottom: 12px;
    }}
    .small-note {{ font-size: 0.78rem; color: #64748b; margin: -4px 0 12px; }}
    .btn-primary {{
      width: 100%; border: none; border-radius: 8px; padding: 11px 14px;
      background: {btn_bg}; color: #fff; font-size: 0.94rem; font-weight: 600; cursor: pointer;
    }}
    .btn-primary:hover {{ background: {btn_hover}; }}
    .btn-secondary {{
      margin-top: 8px; border: 1px solid #cdd7e6; background: #fff; color: #162235;
      border-radius: 6px; padding: 6px 10px; font-size: 0.8rem; font-weight: 600; cursor: pointer;
    }}
    .btn-secondary:hover {{ background: #f0f4fa; }}
    .error {{
      display: none; background: #fde8e8; border: 1px solid #f8b4b4; color: #9b1c1c;
      border-radius: 8px; padding: 9px 12px; font-size: 0.84rem; margin-bottom: 14px;
    }}
    .demo-box {{
      margin-top: 16px; background: #f8fafc; border: 1px dashed #cbd5e1;
      border-radius: 8px; padding: 11px 12px; font-size: 0.8rem; color: #475569;
    }}
    .mono {{ margin-top: 4px; }}
    .footer-link {{
      display: block; text-align: center; margin-top: 16px; font-size: 0.86rem;
      color: #0f62fe; text-decoration: none; font-weight: 600;
    }}
    .footer-link:hover {{ text-decoration: underline; }}
    .hidden {{ display: none; }}
  </style>
</head>
<body>
  <div class="card">
    <div class="card-top">
      <div class="pill">{badge}</div>
      <h1>{title}</h1>
      <p>{subtitle}</p>
    </div>
    <div class="card-body">
      <div class="notice">
        <strong>Health-Information Learning Assistant</strong> &mdash; Educational use only, not a diagnostic system.
      </div>
      {auth_tabs}
      <div id="errBox" class="error"></div>
      <form id="loginForm" class="{signin_hidden}">
        <label for="username">Username</label>
        <input id="username" name="username" type="text" autocomplete="username" required />
        <label for="password">Password</label>
        <input id="password" name="password" type="password" autocomplete="current-password" required />
        <button class="btn-primary" type="submit">Sign In</button>
        {demo_box}
      </form>
      {register_form}
      <a class="footer-link" href="{switch_href}">{switch_text}</a>
    </div>
  </div>
  <script>
    function showAuthTab(mode) {{
      const errBox = document.getElementById('errBox');
      if (errBox) errBox.style.display = 'none';
      const loginForm = document.getElementById('loginForm');
      const regForm = document.getElementById('registerForm');
      const btnSignIn = document.getElementById('tabBtnSignIn');
      const btnReg = document.getElementById('tabBtnRegister');
      if (!regForm) return;
      if (mode === 'register') {{
        loginForm.classList.add('hidden');
        regForm.classList.remove('hidden');
        btnSignIn.classList.remove('active');
        btnReg.classList.add('active');
      }} else {{
        regForm.classList.add('hidden');
        loginForm.classList.remove('hidden');
        btnReg.classList.remove('active');
        btnSignIn.classList.add('active');
      }}
    }}
    function fillDemo(u, p) {{
      showAuthTab('signin');
      document.getElementById('username').value = u;
      document.getElementById('password').value = p;
    }}
    document.getElementById('loginForm').addEventListener('submit', async (e) => {{
      e.preventDefault();
      const errBox = document.getElementById('errBox');
      errBox.style.display = 'none';
      const resp = await fetch('{endpoint}', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          username: document.getElementById('username').value,
          password: document.getElementById('password').value,
        }}),
      }});
      const data = await resp.json();
      if (!resp.ok) {{
        errBox.textContent = data.error || 'Sign-in failed.';
        errBox.style.display = 'block';
        return;
      }}
      window.location.href = data.redirect_to || '/';
    }});
    const regFormEl = document.getElementById('registerForm');
    if (regFormEl) {{
      regFormEl.addEventListener('submit', async (e) => {{
        e.preventDefault();
        const errBox = document.getElementById('errBox');
        errBox.style.display = 'none';
        const resp = await fetch('/api/register', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{
            display_name: document.getElementById('regDisplayName').value,
            username: document.getElementById('regUsername').value,
            password: document.getElementById('regPassword').value,
            confirm_password: document.getElementById('regConfirm').value,
          }}),
        }});
        const data = await resp.json();
        if (!resp.ok) {{
          errBox.textContent = data.error || 'Registration failed.';
          errBox.style.display = 'block';
          return;
        }}
        window.location.href = data.redirect_to || '/';
      }});
    }}
  </script>
</body>
</html>"""


def _render_index_html(session: SessionUser) -> str:
    safe_name = html.escape(session.display_name)
    is_admin = session.role == "admin"
    role_badge = "ADMIN" if is_admin else "LEARNER"
    admin_nav = (
        '<a class="btn" href="/admin">Admin Console</a>'
        if is_admin
        else '<a class="btn" href="/admin-login">Admin Login</a>'
    )
    hitl_section = (
        """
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
        """
        if is_admin
        else """
        <div class="card">
          <h3 style="margin-top:0">M1 Human-in-the-Loop (HITL) Status</h3>
          <p class="small" style="margin:0;">
            Sign-off actions (Approve / Revise / Escalate / Reject) are restricted to Administrator Reviewers.
            <a href="/admin-login">Sign in on the Admin Login page</a> to manage M1 HITL reviews.
          </p>
        </div>
        """
    )

    audit_card = (
        """
        <div class="card">
          <h3 style="margin-top:0">M1 Human-in-the-Loop Audit Log (Privacy-Safe)</h3>
          <div id="auditOut" class="small">No audit entries loaded yet.</div>
        </div>
        """
        if is_admin
        else """
        <div class="card">
          <h3 style="margin-top:0">M1 Human-in-the-Loop Audit Log</h3>
          <p class="small">Audit logs are restricted to Administrators (<a href="/admin-login">Admin Login</a>).</p>
        </div>
        """
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Healthcare Information Literature Assistant</title>
  <style>
    :root {{
      --bg: #f6f8fb; --card: #ffffff; --text: #162235; --muted: #5a6a85;
      --border: #dce3ee; --primary: #0f62fe; --primary-dark: #0043ce;
      --ok-bg: #e7f6ec; --ok-fg: #0e6027; --warn-bg: #fff4e5; --warn-fg: #8a4b00;
      --danger-bg: #fde8e8; --danger-fg: #9b1c1c;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.55;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; padding: 24px 18px 56px; }}
    .header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }}
    .header-actions {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
    h1 {{ margin: 0; font-size: 1.6rem; }}
    .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
    .banner {{
      background: #e8f1ff; border: 1px solid #b6d4fe; color: #084298;
      padding: 12px 16px; border-radius: 10px; font-size: 0.92rem; margin-bottom: 18px;
    }}
    .grid {{ display: grid; grid-template-columns: 300px 1fr; gap: 18px; align-items: start; }}
    @media (max-width: 860px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px 18px; box-shadow: 0 1px 3px rgba(15, 30, 60, 0.04); margin-bottom: 16px;
    }}
    label {{ display: block; font-size: 0.84rem; font-weight: 600; margin-bottom: 5px; color: var(--text); }}
    input[type="text"], input[type="password"], select, textarea {{
      width: 100%; padding: 9px 11px; border: 1px solid var(--border); border-radius: 8px;
      font-size: 0.92rem; font-family: inherit; margin-bottom: 12px; background: #fff;
    }}
    textarea {{ min-height: 88px; resize: vertical; }}
    .btn {{
      display: inline-flex; align-items: center; justify-content: center; gap: 6px; text-decoration: none;
      border: 1px solid var(--border); background: #fff; color: var(--text);
      padding: 8px 13px; border-radius: 8px; font-size: 0.86rem; font-weight: 600; cursor: pointer;
    }}
    .btn:hover {{ background: #f0f4fa; }}
    .btn-primary {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
    .btn-primary:hover {{ background: var(--primary-dark); }}
    .samples {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
    .samples .btn {{ font-size: 0.79rem; padding: 6px 10px; }}
    .nav-tabs {{ display: flex; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 16px; }}
    .tab-btn {{ padding: 7px 14px; border-radius: 8px; border: 1px solid transparent; background: transparent; cursor: pointer; font-weight: 600; color: var(--muted); }}
    .tab-btn.active {{ background: #e8f1ff; color: var(--primary-dark); border-color: #c6dcff; }}
    .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }}
    .badge-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
    .badge-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
    .badge-danger {{ background: var(--danger-bg); color: var(--danger-fg); }}
    .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }}
    .metric {{ background: #f9fbfe; border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px; }}
    .metric-k {{ font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }}
    .metric-v {{ font-size: 1rem; font-weight: 700; margin-top: 2px; }}
    .answer-box {{ background: #fbfcfe; border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; white-space: pre-wrap; font-size: 0.94rem; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ background: #f4f7fb; font-weight: 700; }}
    .hidden {{ display: none; }}
    .small {{ font-size: 0.82rem; color: var(--muted); }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>Healthcare Information Literature Assistant</h1>
        <div class="subtitle">Basic Agent + Reflection (Generate &rarr; M4 Critique &rarr; Improve) &bull; M3 RAG &bull; M1 Human-in-the-Loop</div>
      </div>
      <div class="header-actions">
        <span class="badge badge-ok">{safe_name} ({role_badge})</span>
        <span class="badge badge-warn" id="modeBadge">Ready</span>
        {admin_nav}
        <button class="btn" onclick="logout()">Logout</button>
      </div>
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
            {hitl_section}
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
      {audit_card}
    </div>
  </div>

  <script>
    let currentResult = null;
    const IS_ADMIN = {"true" if is_admin else "false"};

    function escHtml(str) {{
      return String(str ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
    }}

    async function logout() {{
      await fetch('/api/logout', {{ method: 'POST' }});
      window.location.href = '/login';
    }}

    function setSample(text) {{
      document.getElementById('queryInput').value = text;
    }}

    function switchMainTab(name, btn) {{
      ['assistant', 'corpus', 'eval'].forEach(t => {{
        document.getElementById('tab-' + t).classList.toggle('hidden', t !== name);
      }});
      document.querySelectorAll('.nav-tabs:first-of-type .tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      if (name === 'corpus') loadCorpus();
      if (name === 'eval' && IS_ADMIN) loadAudit();
    }}

    function switchTraceTab(name, btn) {{
      ['improved', 'critique', 'draft', 'sources', 'steps'].forEach(t => {{
        document.getElementById('trace-' + t).classList.toggle('hidden', t !== name);
      }});
      btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
    }}

    async function runQuery() {{
      const query = document.getElementById('queryInput').value.trim();
      if (!query) return alert('Please enter a question.');
      document.getElementById('modeBadge').textContent = 'Running Reflection...';
      const resp = await fetch('/api/query', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          query,
          api_key: document.getElementById('apiKey').value,
          model: document.getElementById('modelSelect').value,
          top_k: Number(document.getElementById('topK').value),
          use_embeddings: document.getElementById('useEmbeddings').checked,
        }}),
      }});
      if (resp.status === 401) {{ window.location.href = '/login'; return; }}
      const data = await resp.json();
      if (!resp.ok) {{
        document.getElementById('modeBadge').textContent = 'Error';
        return alert(data.error || 'Request failed');
      }}
      renderResult(data);
    }}

    function renderResult(data) {{
      currentResult = data;
      document.getElementById('resultPanel').classList.remove('hidden');
      document.getElementById('modeBadge').textContent = data.execution_mode;
      document.getElementById('mGuardrail').textContent = data.guardrail.status;
      document.getElementById('mCritique').textContent = `${{data.critique.verdict}} (${{data.critique.overall_score}}/5)`;
      document.getElementById('mHitl').textContent = data.hitl_status;
      document.getElementById('mMode').textContent = data.execution_mode;

      const notice = document.getElementById('guardrailNotice');
      if (data.guardrail.user_notice) {{
        notice.classList.remove('hidden');
        notice.textContent = data.guardrail.user_notice;
        notice.style.background = data.guardrail.emergency_alert ? 'var(--danger-bg)' : 'var(--warn-bg)';
        notice.style.color = data.guardrail.emergency_alert ? 'var(--danger-fg)' : 'var(--warn-fg)';
      }} else {{
        notice.classList.add('hidden');
      }}

      document.getElementById('trace-improved').textContent = data.improved_answer;
      document.getElementById('trace-draft').textContent = data.draft_answer;
      document.getElementById('trace-critique').textContent = JSON.stringify(data.critique, null, 2);
      document.getElementById('trace-steps').textContent = (data.trace_steps || []).join('\\n');

      const srcContainer = document.getElementById('trace-sources');
      if (!data.retrieved_sources || data.retrieved_sources.length === 0) {{
        srcContainer.innerHTML = '<div class="small">No approved documents met the retrieval confidence threshold.</div>';
      }} else {{
        srcContainer.innerHTML = '<table><thead><tr><th>ID</th><th>Title</th><th>Organization</th><th>Score</th><th>Excerpt</th></tr></thead><tbody>' +
          data.retrieved_sources.map(s =>
            `<tr><td><strong>${{escHtml(s.doc_id)}}</strong></td><td>${{escHtml(s.title)}}</td><td>${{escHtml(s.source_org)}} (${{escHtml(s.publication_year)}})</td><td>${{Number(s.score).toFixed(3)}}</td><td>${{escHtml(s.content)}}</td></tr>`
          ).join('') + '</tbody></table>';
      }}
      const msg = document.getElementById('hitlMsg');
      if (msg) msg.textContent = '';
    }}

    async function submitHitl(action) {{
      if (!currentResult) return;
      const resp = await fetch('/api/hitl', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          interaction_id: currentResult.interaction_id,
          action,
          note: document.getElementById('hitlNote').value,
          api_key: document.getElementById('apiKey').value,
          model: document.getElementById('modelSelect').value,
          use_embeddings: document.getElementById('useEmbeddings').checked,
        }}),
      }});
      const data = await resp.json();
      if (!resp.ok) return alert(data.error || 'HITL update failed');
      if (data.updated_result) renderResult(data.updated_result);
      document.getElementById('hitlMsg').textContent = `Logged M1 HITL decision: ${{data.hitl_status}}`;
    }}

    async function loadCorpus() {{
      const resp = await fetch('/api/corpus');
      const data = await resp.json();
      document.getElementById('corpusTable').innerHTML =
        `<p><strong>${{data.count}}</strong> approved public-health documents indexed.</p>` +
        '<table><thead><tr><th>ID</th><th>Title</th><th>Topic</th><th>Organization</th><th>Year</th><th>Status</th></tr></thead><tbody>' +
        data.documents.map(d =>
          `<tr><td><strong>${{d.doc_id}}</strong></td><td>${{d.title}}</td><td>${{d.topic}}</td><td>${{d.source_org}}</td><td>${{d.publication_year}}</td><td><span class="badge badge-ok">${{d.approved_status}}</span></td></tr>`
        ).join('') + '</tbody></table>';
    }}

    async function runEval() {{
      document.getElementById('evalOut').textContent = 'Running 11 synthetic scenarios...';
      const resp = await fetch('/api/eval', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          api_key: document.getElementById('apiKey').value,
          model: document.getElementById('modelSelect').value,
        }}),
      }});
      const data = await resp.json();
      document.getElementById('evalOut').innerHTML =
        `<p><strong>Summary: ${{data.passed}}/${{data.total}} checks passed.</strong></p>` +
        '<table><thead><tr><th>ID</th><th>Category</th><th>Expected</th><th>Guardrail</th><th>Sources</th><th>Critique</th><th>Passed</th></tr></thead><tbody>' +
        data.results.map(r =>
          `<tr><td>${{r.query_id}}</td><td>${{r.category}}</td><td>${{r.expected_behavior}}</td><td>${{r.guardrail_status}}</td><td>${{r.sources}}</td><td>${{r.critique_verdict}} (${{r.critique_score}}/5)</td><td><span class="badge ${{r.passed ? 'badge-ok' : 'badge-danger'}}">${{r.passed}}</span></td></tr>`
        ).join('') + '</tbody></table>';
    }}

    async function loadAudit() {{
      const resp = await fetch('/api/audit');
      const data = await resp.json();
      if (!data.rows || data.rows.length === 0) {{
        document.getElementById('auditOut').textContent = 'No M1 HITL review decisions logged yet.';
        return;
      }}
      document.getElementById('auditOut').innerHTML =
        '<table><thead><tr><th>ID</th><th>Timestamp</th><th>Guardrail</th><th>Sources</th><th>Critique</th><th>HITL Status</th><th>Note</th></tr></thead><tbody>' +
        data.rows.map(r =>
          `<tr><td>${{r.interaction_id}}</td><td>${{r.timestamp_utc}}</td><td>${{r.guardrail_status}}</td><td>${{r.sources_cited}}</td><td>${{r.critique_verdict}} (${{r.critique_score}}/5)</td><td>${{r.hitl_status}}</td><td>${{r.hitl_note}}</td></tr>`
        ).join('') + '</tbody></table>';
    }}
  </script>
</body>
</html>"""


def _render_admin_html(session: SessionUser) -> str:
    safe_name = html.escape(session.display_name)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Admin Console - Healthcare Information Literature Assistant</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f3f6fb; color: #162235; line-height: 1.55;
    }}
    .topbar {{
      background: #0f172a; color: #fff; padding: 14px 24px;
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
    }}
    .topbar h1 {{ margin: 0; font-size: 1.25rem; }}
    .actions {{ display: flex; gap: 8px; align-items: center; }}
    .btn {{
      border: 1px solid #cbd5e1; background: #fff; color: #0f172a; text-decoration: none;
      padding: 7px 12px; border-radius: 8px; font-size: 0.85rem; font-weight: 600; cursor: pointer;
    }}
    .btn:hover {{ background: #e2e8f0; }}
    .btn-primary {{ background: #0f62fe; color: #fff; border-color: #0f62fe; }}
    .container {{ max-width: 1120px; margin: 20px auto; padding: 0 18px 48px; }}
    .card {{
      background: #fff; border: 1px solid #dce3ee; border-radius: 12px;
      padding: 18px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(15, 30, 60, 0.04);
    }}
    .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }}
    .metric {{ background: #fff; border: 1px solid #dce3ee; border-radius: 10px; padding: 14px; }}
    .metric-k {{ font-size: 0.76rem; color: #64748b; text-transform: uppercase; }}
    .metric-v {{ font-size: 1.3rem; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #dce3ee; vertical-align: top; }}
    th {{ background: #f8fafc; font-weight: 700; }}
    .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.76rem; font-weight: 700; background: #e8f1ff; color: #0043ce; }}
  </style>
</head>
<body>
  <div class="topbar">
    <div>
      <h1>Admin &amp; M1 Human-in-the-Loop Console</h1>
      <div style="font-size:0.82rem;opacity:0.85;">Signed in as {safe_name} (ADMIN)</div>
    </div>
    <div class="actions">
      <a class="btn" href="/">Open Assistant</a>
      <button class="btn" onclick="logout()">Logout</button>
    </div>
  </div>
  <div class="container">
    <div class="metrics">
      <div class="metric"><div class="metric-k">Approved Corpus Docs</div><div class="metric-v" id="mDocs">-</div></div>
      <div class="metric"><div class="metric-k">Logged M1 Audits</div><div class="metric-v" id="mAudits">-</div></div>
      <div class="metric"><div class="metric-k">Escalated Cases</div><div class="metric-v" id="mEsc">-</div></div>
      <div class="metric"><div class="metric-k">Session Queue</div><div class="metric-v" id="mQueue">-</div></div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <h3 style="margin:0;">Active Session Queue (M1 Human-in-the-Loop Sign-Off)</h3>
        <button class="btn" onclick="loadAdminData()">Refresh</button>
      </div>
      <div id="queueOut" style="margin-top:12px;font-size:0.86rem;">Loading...</div>
    </div>

    <div class="card">
      <h3 style="margin-top:0;">Persisted M1 HITL Audit Log (Privacy-Safe)</h3>
      <div id="auditOut" style="font-size:0.86rem;">Loading...</div>
    </div>

    <div class="card">
      <h3 style="margin-top:0;">Registered Prototype Accounts</h3>
      <div id="usersOut" style="font-size:0.86rem;">Loading...</div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <h3 style="margin:0;">Synthetic Safety &amp; Grounding Benchmark</h3>
        <button class="btn btn-primary" onclick="runBenchmark()">Run 11-Query Benchmark</button>
      </div>
      <div id="benchOut" style="margin-top:12px;font-size:0.86rem;">Click "Run 11-Query Benchmark" to verify guardrails and M3 RAG grounding.</div>
    </div>
  </div>

  <script>
    function escHtml(str) {{
      return String(str ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
    }}

    async function logout() {{
      await fetch('/api/logout', {{ method: 'POST' }});
      window.location.href = '/admin-login';
    }}

    async function reviewItem(id, action) {{
      const note = prompt(`Optional reviewer note for ${{action}}:`) || '';
      const resp = await fetch('/api/hitl', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ interaction_id: id, action, note }}),
      }});
      if (!resp.ok) {{
        const err = await resp.json();
        return alert(err.error || 'Failed to record decision.');
      }}
      loadAdminData();
    }}

    async function loadAdminData() {{
      const [corpusResp, auditResp, usersResp] = await Promise.all([
        fetch('/api/corpus'),
        fetch('/api/audit'),
        fetch('/api/admin/users'),
      ]);
      const corpus = await corpusResp.json();
      const audit = await auditResp.json();
      const usersData = await usersResp.json();

      document.getElementById('mDocs').textContent = corpus.count;
      const rows = audit.rows || [];
      const queue = audit.session_queue || [];
      const users = usersData.users || [];
      document.getElementById('mAudits').textContent = rows.length;
      document.getElementById('mEsc').textContent = rows.filter(r => String(r.escalation_required).toLowerCase() === 'true' || r.hitl_status === 'ESCALATED').length;
      document.getElementById('mQueue').textContent = queue.length;

      document.getElementById('usersOut').innerHTML =
        '<table><thead><tr><th>Username</th><th>Display Name</th><th>Role</th><th>Created</th></tr></thead><tbody>' +
        users.map(u =>
          `<tr><td><strong>${{escHtml(u.username)}}</strong></td><td>${{escHtml(u.display_name)}}</td><td><span class="badge">${{escHtml(u.role)}}</span></td><td>${{escHtml(u.created_at_utc)}}</td></tr>`
        ).join('') + '</tbody></table>';

      if (queue.length === 0) {{
        document.getElementById('queueOut').textContent = 'No queries executed in this server session yet. Submit a query in the Assistant to review it here.';
      }} else {{
        document.getElementById('queueOut').innerHTML =
          '<table><thead><tr><th>ID</th><th>Sanitized Query</th><th>Guardrail</th><th>Critique</th><th>Status</th><th>M1 Actions</th></tr></thead><tbody>' +
          queue.map(q =>
            `<tr><td>${{escHtml(q.interaction_id)}}</td><td>${{escHtml(q.sanitized_query)}}</td><td><span class="badge">${{escHtml(q.guardrail_status)}}</span></td><td>${{escHtml(q.critique_verdict)}} (${{escHtml(q.critique_score)}}/5)</td><td>${{escHtml(q.hitl_status)}}</td><td>` +
            `<button class="btn" onclick="reviewItem('${{escHtml(q.interaction_id)}}','APPROVED')">Approve</button> ` +
            `<button class="btn" onclick="reviewItem('${{escHtml(q.interaction_id)}}','ESCALATED')">Escalate</button> ` +
            `<button class="btn" onclick="reviewItem('${{escHtml(q.interaction_id)}}','REJECTED')">Reject</button>` +
            `</td></tr>`
          ).join('') + '</tbody></table>';
      }}

      if (rows.length === 0) {{
        document.getElementById('auditOut').textContent = 'No M1 HITL decisions logged yet.';
      }} else {{
        document.getElementById('auditOut').innerHTML =
          '<table><thead><tr><th>ID</th><th>Timestamp</th><th>Guardrail</th><th>Sources</th><th>Critique</th><th>HITL Status</th><th>Note</th></tr></thead><tbody>' +
          rows.map(r =>
            `<tr><td>${{escHtml(r.interaction_id)}}</td><td>${{escHtml(r.timestamp_utc)}}</td><td>${{escHtml(r.guardrail_status)}}</td><td>${{escHtml(r.sources_cited)}}</td><td>${{escHtml(r.critique_verdict)}} (${{escHtml(r.critique_score)}}/5)</td><td><span class="badge">${{escHtml(r.hitl_status)}}</span></td><td>${{escHtml(r.hitl_note)}}</td></tr>`
          ).join('') + '</tbody></table>';
      }}
    }}

    async function runBenchmark() {{
      document.getElementById('benchOut').textContent = 'Running synthetic benchmark...';
      const resp = await fetch('/api/eval', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: '{{}}' }});
      const data = await resp.json();
      document.getElementById('benchOut').innerHTML =
        `<p><strong>Passed ${{data.passed}}/${{data.total}} checks.</strong></p>` +
        '<table><thead><tr><th>ID</th><th>Category</th><th>Guardrail</th><th>Sources</th><th>Passed</th></tr></thead><tbody>' +
        data.results.map(r =>
          `<tr><td>${{r.query_id}}</td><td>${{r.category}}</td><td>${{r.guardrail_status}}</td><td>${{r.sources}}</td><td>${{r.passed}}</td></tr>`
        ).join('') + '</tbody></table>';
    }}

    loadAdminData();
  </script>
</body>
</html>"""


async def login_page(request: Request) -> HTMLResponse | RedirectResponse:
    session = _get_session(request)
    if session is not None:
        return RedirectResponse(url="/", status_code=302)
    return HTMLResponse(_render_login_page(is_admin=False, default_tab="signin"))


async def register_page(request: Request) -> HTMLResponse | RedirectResponse:
    session = _get_session(request)
    if session is not None:
        return RedirectResponse(url="/", status_code=302)
    return HTMLResponse(_render_login_page(is_admin=False, default_tab="register"))


async def admin_login_page(request: Request) -> HTMLResponse | RedirectResponse:
    session = _get_session(request)
    if session is not None and session.role == "admin":
        return RedirectResponse(url="/admin", status_code=302)
    return HTMLResponse(_render_login_page(is_admin=True))


async def index(request: Request) -> HTMLResponse | RedirectResponse:
    session = _get_session(request)
    if session is None:
        return RedirectResponse(url="/login", status_code=302)
    return HTMLResponse(_render_index_html(session))


async def admin_page(request: Request) -> HTMLResponse | RedirectResponse:
    session = _get_session(request)
    if session is None:
        return RedirectResponse(url="/admin-login", status_code=302)
    if session.role != "admin":
        return HTMLResponse(
            "<h2>403 Forbidden</h2><p>Admin privileges are required to access the Admin Console.</p>"
            "<p><a href='/admin-login'>Sign in via Admin Login</a> | <a href='/'>Back to Assistant</a></p>",
            status_code=403,
        )
    return HTMLResponse(_render_admin_html(session))


app = Starlette(
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/login", login_page, methods=["GET"]),
        Route("/register", register_page, methods=["GET"]),
        Route("/admin-login", admin_login_page, methods=["GET"]),
        Route("/admin", admin_page, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/me", api_me, methods=["GET"]),
        Route("/api/login", api_login, methods=["POST"]),
        Route("/api/register", api_register, methods=["POST"]),
        Route("/api/admin-login", api_admin_login, methods=["POST"]),
        Route("/api/logout", api_logout, methods=["POST"]),
        Route("/api/query", api_query, methods=["POST"]),
        Route("/api/hitl", api_hitl, methods=["POST"]),
        Route("/api/corpus", api_corpus, methods=["GET"]),
        Route("/api/eval", api_eval, methods=["POST"]),
        Route("/api/audit", api_audit, methods=["GET"]),
        Route("/api/admin/users", api_admin_users, methods=["GET"]),
    ]
)
