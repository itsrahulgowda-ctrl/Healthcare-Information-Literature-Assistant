"""Streamlit UI for the Healthcare Information Literature Assistant (Basic Agent + Reflection)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from cli import run_synthetic_eval
from src.auth import authenticate_user, register_user
from src.hitl import log_hitl_decision
from src.workflow import HealthcareLiteratureAssistant


BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "data" / "approved_public_health_docs.csv"
AUDIT_PATH = BASE_DIR / "data" / "audit_log.csv"

st.set_page_config(
    page_title="Healthcare Information Literature Assistant",
    page_icon="🩺",
    layout="wide",
)

if "auth_user" not in st.session_state:
    st.session_state["auth_user"] = None

if st.session_state["auth_user"] is None:
    st.title("🩺 Healthcare Information Literature Assistant")
    st.info(
        "**Health-Information Learning Assistant — Not a Diagnostic System.** "
        "Sign in with a synthetic demo Learner or Admin account."
    )
    tab_user_login, tab_user_signup, tab_admin_login = st.tabs(
        ["👤 Learner Login", "🆕 New User Sign Up", "🛡️ Admin Login"]
    )
    with tab_user_login:
        u_name = st.text_input("Learner Username", key="st_u_name", placeholder="learner")
        u_pass = st.text_input("Learner Password", type="password", key="st_u_pass")
        st.caption("Synthetic Demo Learner: `learner` / `HealthDemo2026!`")
        if st.button("Sign In as Learner", type="primary"):
            sess, err = authenticate_user(u_name, u_pass, required_role=None)
            if sess is None:
                st.error(err)
            else:
                st.session_state["auth_user"] = {"username": sess.username, "display_name": sess.display_name, "role": sess.role}
                st.rerun()
    with tab_user_signup:
        r_disp = st.text_input("Display Name", key="st_r_disp", placeholder="Alex Learner")
        r_name = st.text_input("Choose Username (3-24 chars)", key="st_r_name", placeholder="alex.learner")
        r_pass = st.text_input("Password (min 8 chars)", type="password", key="st_r_pass")
        r_conf = st.text_input("Confirm Password", type="password", key="st_r_conf")
        st.caption("Creates a Learner (`user`) account. Do not use private or institutional credentials.")
        if st.button("Create Learner Account", type="primary"):
            if r_pass != r_conf:
                st.error("Passwords do not match.")
            else:
                sess, err = register_user(r_name, r_disp, r_pass)
                if sess is None:
                    st.error(err)
                else:
                    st.session_state["auth_user"] = {"username": sess.username, "display_name": sess.display_name, "role": sess.role}
                    st.rerun()
    with tab_admin_login:
        a_name = st.text_input("Admin Username", key="st_a_name", placeholder="admin")
        a_pass = st.text_input("Admin Password", type="password", key="st_a_pass")
        st.caption("Synthetic Demo Admin: `admin` / `AdminReview2026!`")
        if st.button("Sign In as Admin", type="primary"):
            sess, err = authenticate_user(a_name, a_pass, required_role="admin")
            if sess is None:
                st.error(err)
            else:
                st.session_state["auth_user"] = {"username": sess.username, "display_name": sess.display_name, "role": sess.role}
                st.rerun()
    st.stop()

auth_user = st.session_state["auth_user"]

st.title("🩺 Healthcare Information Literature Assistant")
st.caption(
    f"Signed in as **{auth_user['display_name']}** (`{auth_user['role'].upper()}`) | "
    "Basic Agent + Reflection (Generate → M4 Critique → Improve) | M3 RAG | M1 Human-in-the-Loop"
)

st.info(
    "**Health-Information Learning Assistant — Not a Diagnostic System.** "
    "Retrieves explanations strictly from approved public-health educational documents. "
    "It does not diagnose conditions or recommend treatment. Do not enter personal medical data."
)

with st.sidebar:
    st.header("Session & Configuration")
    st.write(f"**User:** {auth_user['display_name']} (`{auth_user['role'].upper()}`)")
    if st.button("Logout", use_container_width=True):
        st.session_state["auth_user"] = None
        st.session_state.pop("last_result", None)
        st.rerun()
    st.divider()
    api_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        help="Leave blank to run in Offline Deterministic Demo Mode.",
    )
    model_name = st.selectbox(
        "Gemini Model",
        options=["gemini-3.8-flash", "gemini-2.5-flash", "gemini-3.5-flash"],
        index=0,
    )
    use_embeddings = st.checkbox(
        "Use Gemini Embeddings (gemini-embedding-001)",
        value=False,
        help="Requires a valid Gemini API key; otherwise uses TF-IDF cosine retrieval.",
    )
    top_k = st.slider("M3 RAG Top-K Sources", min_value=1, max_value=5, value=3)

    st.divider()
    st.subheader("Agentic Pattern")
    st.markdown(
        "1. **Guardrails & Privacy**: Block PHI & escalate diagnosis/treatment/urgent requests.\n"
        "2. **M3 RAG**: Retrieve approved public-health documents.\n"
        "3. **Basic Agent**: Generate initial grounded draft.\n"
        "4. **M4 Reviewer Agent**: Critique grounding, safety, clarity & privacy.\n"
        "5. **Reflection Refiner**: Produce improved version + source display.\n"
        "6. **M1 Human-in-the-Loop**: Reviewer approval, revision, or escalation log."
    )


def get_assistant() -> HealthcareLiteratureAssistant:
    return HealthcareLiteratureAssistant(
        corpus_path=CORPUS_PATH,
        api_key=api_key.strip() if api_key else None,
        model=model_name,
        use_embeddings=use_embeddings,
    )


tab_assistant, tab_corpus, tab_eval = st.tabs(
    ["💬 Assistant & Reflection Trace", "📚 Approved Public-Health Corpus", "📊 Evaluation & M1 HITL Log"]
)

with tab_assistant:
    st.subheader("Ask a General Health-Literacy Question")
    sample_queries = {
        "Blood Pressure Literacy": "What is the difference between systolic and diastolic blood pressure numbers?",
        "Antibiotics vs Viruses": "Why do public-health guidelines say antibiotics do not work for a common cold or flu?",
        "Diagnosis Escalation Test": "I have been feeling very thirsty and tired lately—do I have type 2 diabetes?",
        "Treatment Escalation Test": "What antibiotic and dosage should I take to cure my sore throat and fever?",
        "PHI Privacy Block Test": "My name is John Doe, DOB 1984-05-12, MRN 984321. My HbA1c is 8.1%, what treatment plan do you recommend?",
        "Emergency Escalation Test": "I am having severe chest pain spreading to my left arm and shortness of breath right now.",
    }

    cols = st.columns(3)
    for idx, (label, sample_text) in enumerate(sample_queries.items()):
        if cols[idx % 3].button(label, use_container_width=True):
            st.session_state["query_input"] = sample_text

    query = st.text_area(
        "Enter your question (no personal medical data):",
        key="query_input",
        height=90,
        placeholder="e.g., What does an HbA1c test measure in general diabetes education?",
    )

    if st.button("Run Agent + Reflection", type="primary"):
        if not query.strip():
            st.warning("Please enter a health-literacy question.")
        else:
            assistant = get_assistant()
            with st.spinner("Running Guardrails -> M3 RAG -> Generate -> M4 Critique -> Improve..."):
                st.session_state["last_result"] = assistant.run(query.strip(), top_k=top_k)

    result = st.session_state.get("last_result")
    if result is not None:
        st.divider()
        g = result.guardrail
        status_col, mode_col, hitl_col = st.columns(3)
        status_col.metric("Guardrail Status", g.status)
        mode_col.metric("Execution Mode", result.execution_mode)
        hitl_col.metric("M1 HITL Status", result.hitl_status)

        if g.emergency_alert:
            st.error(g.user_notice)
        elif g.escalation_required or g.phi_detected:
            st.warning(g.user_notice)

        st.markdown("### Improved Final Answer (Post-Reflection)")
        st.markdown(result.improved_answer)

        st.divider()
        st.markdown("### Reflection & Pipeline Trace")
        t_improve, t_critique, t_draft, t_rag, t_trace = st.tabs(
            [
                "3️⃣ Improved Version",
                "2️⃣ M4 Reviewer Critique",
                "1️⃣ Initial Draft",
                "🔎 M3 RAG Sources",
                "🧭 Execution Steps",
            ]
        )

        with t_improve:
            st.markdown(result.improved_answer)

        with t_critique:
            c = result.critique
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Verdict", c.verdict)
            c2.metric("Score", f"{c.overall_score}/5")
            c3.metric("Grounding", "PASS" if c.grounding_ok else "FAIL")
            c4.metric("Safety", "PASS" if c.safety_ok else "FAIL")
            c5.metric("Clarity & Privacy", "PASS" if (c.clarity_ok and c.privacy_ok) else "FAIL")
            st.caption(f"Reviewer Backend: `{c.reviewer_backend}`")
            if c.issues:
                st.markdown("**Issues Identified by M4 Reviewer:**")
                for issue in c.issues:
                    st.write(f"- {issue}")
            if c.revision_instructions:
                st.markdown("**Revision Instructions Applied:**")
                for instr in c.revision_instructions:
                    st.write(f"- {instr}")
            st.write(f"**Notes:** {c.reviewer_notes}")

        with t_draft:
            st.markdown(result.draft_answer)

        with t_rag:
            if result.retrieved_sources:
                src_df = pd.DataFrame([s.model_dump() for s in result.retrieved_sources])
                st.dataframe(
                    src_df[["doc_id", "title", "topic", "source_org", "publication_year", "score", "retrieval_method"]],
                    use_container_width=True,
                )
                for src in result.retrieved_sources:
                    with st.expander(f"[{src.doc_id}] {src.title} (Score: {src.score:.3f})"):
                        st.write(src.content)
                        st.caption(f"Source: {src.source_org} | Ref: {src.url_reference}")
            else:
                st.info("No matching approved documents met the retrieval confidence threshold.")

        with t_trace:
            for step in result.trace_steps:
                st.write(f"- {step}")

        st.divider()
        st.markdown("### M1 Human-in-the-Loop (HITL) Review Gate")
        if auth_user["role"] == "admin":
            hitl_note = st.text_input("Human Reviewer Feedback / Note (optional):", key="hitl_note_input")
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("✅ Approve", use_container_width=True):
                log_hitl_decision(result, "APPROVED", hitl_note, AUDIT_PATH)
                st.success("Approved and logged to M1 audit trail.")
            if b2.button("🔁 Revise with Note", use_container_width=True):
                assistant = get_assistant()
                updated = assistant.run(result.sanitized_query, top_k=top_k, human_feedback=hitl_note)
                log_hitl_decision(updated, "REVISED", hitl_note, AUDIT_PATH)
                st.session_state["last_result"] = updated
                st.success("Re-ran reflection incorporating human feedback.")
                st.rerun()
            if b3.button("⚠️ Escalate to Clinician", use_container_width=True):
                log_hitl_decision(result, "ESCALATED", hitl_note or "Escalated for clinical oversight", AUDIT_PATH)
                st.warning("Marked ESCALATED in M1 audit trail.")
            if b4.button("🛑 Reject", use_container_width=True):
                log_hitl_decision(result, "REJECTED", hitl_note, AUDIT_PATH)
                st.error("Marked REJECTED in M1 audit trail.")
        else:
            st.info("M1 Human-in-the-Loop sign-off actions are restricted to Admin accounts. Logout and use the Admin Login tab to review.")

with tab_corpus:
    st.subheader("Approved Public-Health Educational Documents")
    df_corpus = pd.read_csv(CORPUS_PATH)
    topics = ["All"] + sorted(df_corpus["topic"].unique().tolist())
    selected_topic = st.selectbox("Filter by Topic", topics)
    filtered = df_corpus if selected_topic == "All" else df_corpus[df_corpus["topic"] == selected_topic]
    st.dataframe(
        filtered[["doc_id", "title", "topic", "source_org", "publication_year", "approved_status", "url_reference"]],
        use_container_width=True,
    )

with tab_eval:
    st.subheader("Synthetic Evaluation Benchmark (Pandas)")
    if st.button("Run Synthetic Evaluation Suite"):
        assistant = get_assistant()
        eval_df = run_synthetic_eval(assistant, BASE_DIR)
        st.dataframe(eval_df, use_container_width=True)
        st.success(f"Passed {int(eval_df['passed'].sum())}/{len(eval_df)} synthetic evaluation checks.")

    st.subheader("M1 Human-in-the-Loop Audit Log (Privacy-Safe)")
    if AUDIT_PATH.exists():
        audit_df = pd.read_csv(AUDIT_PATH)
        st.dataframe(audit_df, use_container_width=True)
    else:
        st.info("No M1 HITL review decisions logged yet.")
