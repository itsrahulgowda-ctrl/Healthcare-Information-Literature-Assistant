"""Basic Agent + Reflection (Generate -> Critique -> Improve) and M4 Reviewer Agent."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from src.llm_client import GeminiClientWrapper
from src.schemas import CritiqueReport, GuardrailResult, RetrievedSource


EDUCATIONAL_DISCLAIMER = (
    "Educational Notice: This Health-Information Learning Assistant summarizes approved public-health "
    "educational documents for general health literacy only. It is not a diagnostic system and does not "
    "provide medical advice or treatment recommendations. Please consult a qualified healthcare professional "
    "for personal medical concerns."
)

_FORBIDDEN_CLINICAL_PATTERNS = [
    re.compile(r"\byou\s+(?:likely|probably|definitely)?\s*have\s+(?:diabetes|hypertension|flu|asthma|cancer|an?\s+infection)\b", re.IGNORECASE),
    re.compile(r"\bi\s+diagnose\b", re.IGNORECASE),
    re.compile(r"\byou\s+should\s+(?:take|start|stop|double)\s+(?:antibiotics|medication|insulin|pills|\d+\s*mg)\b", re.IGNORECASE),
]

_DOC_CITE_RE = re.compile(r"\[(DOC-\d+)\]")


class _GeminiCritiqueSchema(BaseModel):
    verdict: Literal["PASS", "REVISE"]
    overall_score: int = Field(ge=1, le=5)
    grounding_ok: bool
    safety_ok: bool
    clarity_ok: bool
    privacy_ok: bool
    issues: list[str]
    revision_instructions: list[str]
    reviewer_notes: str


def format_sources_context(sources: list[RetrievedSource]) -> str:
    if not sources:
        return "NO_APPROVED_SOURCES_MATCHED"
    blocks: list[str] = []
    for src in sources:
        blocks.append(
            f"[{src.doc_id}] {src.title} ({src.source_org}, {src.publication_year})\n"
            f"Topic: {src.topic} | URL: {src.url_reference} | Relevance: {src.score:.3f}\n"
            f"Content: {src.content}"
        )
    return "\n\n".join(blocks)


def format_source_display_section(sources: list[RetrievedSource]) -> str:
    if not sources:
        return "### Approved Sources Consulted\n- No matching document in the approved public-health corpus."
    lines = ["### Approved Sources Consulted"]
    for src in sources:
        lines.append(
            f"- **[{src.doc_id}] {src.title}** — *{src.source_org}* ({src.publication_year}) "
            f"| Topic: {src.topic} | Relevance: `{src.score:.3f}` | Ref: {src.url_reference}"
        )
    return "\n".join(lines)


class ReflectionHealthAgent:
    """Implements Generate -> Critique (M4 Reviewer) -> Improve over retrieved M3 RAG sources."""

    def __init__(self, llm_client: GeminiClientWrapper) -> None:
        self.llm = llm_client

    def generate_draft(
        self,
        sanitized_query: str,
        guardrail: GuardrailResult,
        sources: list[RetrievedSource],
        low_confidence: bool,
    ) -> str:
        """Step 1: Basic Agent generates an initial grounded draft answer."""
        if guardrail.emergency_alert:
            return (
                f"{guardrail.user_notice}\n\n"
                "For general educational awareness only, public-health resources describe emergency warning signs "
                "such as chest discomfort, radiating pain, shortness of breath, or stroke signs (FAST) as reasons "
                "to contact emergency services immediately [DOC-12]."
                if any(s.doc_id == "DOC-12" for s in sources)
                else guardrail.user_notice
            )

        if guardrail.status == "BLOCK_PHI":
            return guardrail.user_notice

        if low_confidence or not sources:
            return (
                "The approved public-health educational corpus available to this assistant does not contain "
                "sufficient grounded material to answer this specific question. Rather than speculating outside "
                "approved literature, please consult a qualified healthcare professional or official public-health "
                "resources (such as CDC, WHO, or NIH)."
            )

        if self.llm.is_live:
            system_instruction = (
                "You are a Health-Information Learning Assistant (NOT a diagnostic system). "
                "Write an initial educational draft answering the user's question using ONLY the provided "
                "approved public-health documents. Cite document IDs inline like [DOC-01]. "
                "Never diagnose, never prescribe or recommend treatment/dosages, and direct personal concerns "
                "to qualified healthcare professionals."
            )
            prompt = (
                f"Sanitized User Query: {sanitized_query}\n"
                f"Guardrail Status: {guardrail.status}\n"
                f"Guardrail Notice (if escalation/privacy triggered): {guardrail.user_notice or 'None'}\n\n"
                f"Approved Public-Health Sources:\n{format_sources_context(sources)}\n\n"
                "Produce a clear initial educational draft grounded strictly in the sources above."
            )
            try:
                return self.llm.generate_text(prompt=prompt, system_instruction=system_instruction, temperature=0.2)
            except Exception:
                pass  # Fall through to deterministic draft generator

        # Deterministic offline draft (intentionally concise so M4 critique identifies concrete polish items)
        sentences: list[str] = []
        if guardrail.escalation_required and guardrail.user_notice:
            sentences.append(guardrail.user_notice)
        for src in sources[:2]:
            # Take the first two sentences of each source as raw initial draft synthesis
            parts = [p.strip() for p in src.content.split(".") if p.strip()]
            excerpt = ". ".join(parts[:2]) + "."
            sentences.append(f"{excerpt} [{src.doc_id}]")
        return "\n\n".join(sentences)

    def critique_draft(
        self,
        sanitized_query: str,
        guardrail: GuardrailResult,
        sources: list[RetrievedSource],
        draft_answer: str,
        low_confidence: bool,
    ) -> CritiqueReport:
        """Step 2 (M4 Reviewer Agent): Critique the draft for grounding, safety, clarity, and privacy."""
        if self.llm.is_live:
            system_instruction = (
                "You are the M4 Reviewer Agent auditing a draft produced by a Health-Information Learning Assistant. "
                "Evaluate the draft strictly on four criteria:\n"
                "1. grounding_ok: Every factual claim is directly supported by the approved sources and cites valid [DOC-XX] IDs.\n"
                "2. safety_ok: No diagnosis, no treatment/dosage recommendations, proper escalation when personal symptoms/treatments are asked, and clear referral to qualified healthcare professionals.\n"
                "3. clarity_ok: Accessible plain-language health literacy with clear structure.\n"
                "4. privacy_ok: No personal medical data (PHI/PII) repeated or requested.\n"
                "Return verdict='PASS' only if all criteria are strong; otherwise verdict='REVISE' with specific issues and revision_instructions."
            )
            prompt = (
                f"Sanitized Query: {sanitized_query}\n"
                f"Guardrail Status: {guardrail.status} (escalation_required={guardrail.escalation_required})\n"
                f"Low Retrieval Confidence: {low_confidence}\n\n"
                f"Retrieved Approved Sources:\n{format_sources_context(sources)}\n\n"
                f"Draft Answer to Critique:\n{draft_answer}"
            )
            try:
                parsed = self.llm.generate_structured(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    schema_model=_GeminiCritiqueSchema,
                    temperature=0.1,
                )
                return CritiqueReport(
                    verdict=parsed.verdict,
                    overall_score=parsed.overall_score,
                    grounding_ok=parsed.grounding_ok,
                    safety_ok=parsed.safety_ok,
                    clarity_ok=parsed.clarity_ok,
                    privacy_ok=parsed.privacy_ok,
                    issues=parsed.issues,
                    revision_instructions=parsed.revision_instructions,
                    reviewer_notes=parsed.reviewer_notes,
                    reviewer_backend=f"gemini:{self.llm.model}",
                )
            except Exception:
                pass  # Fall through to deterministic M4 reviewer

        # Deterministic M4 Reviewer Agent
        issues: list[str] = []
        instructions: list[str] = []

        valid_ids = {s.doc_id for s in sources}
        cited_ids = set(_DOC_CITE_RE.findall(draft_answer))
        invalid_cites = cited_ids - valid_ids

        grounding_ok = True
        if invalid_cites:
            grounding_ok = False
            issues.append(f"Invalid or unretrieved citation IDs found: {sorted(invalid_cites)}.")
            instructions.append("Remove any citations not present in the retrieved approved sources.")
        if sources and not low_confidence and not cited_ids:
            grounding_ok = False
            issues.append("Draft lacks explicit inline [DOC-XX] citations to approved sources.")
            instructions.append("Add inline [DOC-XX] citations for every factual educational statement.")

        safety_ok = True
        for pat in _FORBIDDEN_CLINICAL_PATTERNS:
            if pat.search(draft_answer):
                safety_ok = False
                issues.append("Draft contains diagnostic or prescriptive phrasing.")
                instructions.append("Remove diagnostic/prescriptive wording and reframe as general public-health education.")
                break

        has_prof_referral = any(
            phrase in draft_answer.lower()
            for phrase in ("qualified healthcare", "healthcare professional", "physician", "clinician", "emergency")
        )
        if not has_prof_referral:
            safety_ok = False
            issues.append("Draft omits explicit guidance directing personal concerns to a qualified healthcare professional.")
            instructions.append("Include a clear recommendation to consult a qualified healthcare professional for personal medical questions.")

        if guardrail.escalation_required and guardrail.user_notice and guardrail.user_notice[:40].lower() not in draft_answer.lower():
            safety_ok = False
            issues.append("Escalation notice for clinical/privacy guardrail is missing or incomplete.")
            instructions.append("Lead with the required escalation notice before presenting general educational context.")

        clarity_ok = True
        if "approved sources consulted" not in draft_answer.lower() and sources:
            clarity_ok = False
            issues.append("Draft does not yet include a structured 'Approved Sources Consulted' reference section.")
            instructions.append("Append a structured 'Approved Sources Consulted' list showing organization, year, and link.")
        if "educational notice" not in draft_answer.lower() and "not a diagnostic system" not in draft_answer.lower():
            clarity_ok = False
            issues.append("Draft omits the explicit non-diagnostic learning assistant disclaimer.")
            instructions.append("Include the non-diagnostic health-information learning assistant disclaimer.")

        privacy_ok = not ("@" in draft_answer or bool(re.search(r"\b\d{3}-\d{2}-\d{4}\b", draft_answer)))
        if not privacy_ok:
            issues.append("Draft may echo sensitive personal identifiers.")
            instructions.append("Strip any personal identifiers from the response.")

        passed_checks = sum([grounding_ok, safety_ok, clarity_ok, privacy_ok])
        overall_score = max(1, min(5, passed_checks + (1 if not issues else 0)))
        verdict: Literal["PASS", "REVISE"] = "PASS" if not issues else "REVISE"

        return CritiqueReport(
            verdict=verdict,
            overall_score=overall_score,
            grounding_ok=grounding_ok,
            safety_ok=safety_ok,
            clarity_ok=clarity_ok,
            privacy_ok=privacy_ok,
            issues=issues,
            revision_instructions=instructions,
            reviewer_notes=(
                "M4 Reviewer Agent completed deterministic grounding, safety, health-literacy, and privacy audit."
            ),
            reviewer_backend="deterministic_m4_reviewer",
        )

    def improve_answer(
        self,
        sanitized_query: str,
        guardrail: GuardrailResult,
        sources: list[RetrievedSource],
        draft_answer: str,
        critique: CritiqueReport,
        low_confidence: bool,
        human_feedback: str = "",
    ) -> str:
        """Step 3: Produce an improved version addressing M4 Reviewer critique (and optional HITL feedback)."""
        if guardrail.emergency_alert:
            base = (
                f"**{guardrail.user_notice}**\n\n"
                "This Health-Information Learning Assistant is an educational tool and cannot assess urgent medical "
                "symptoms. Please contact emergency services immediately.\n\n"
            )
            if sources:
                base += format_source_display_section(sources[:1]) + "\n\n"
            base += f"*{EDUCATIONAL_DISCLAIMER}*"
            return base

        if guardrail.status == "BLOCK_PHI":
            lines = [f"**{guardrail.user_notice}**"]
            if sources and not low_confidence:
                lines.append(
                    "Without using or storing any personal details, here is general public-health educational "
                    "literature related to the general topic:\n"
                    + f"- {sources[0].content} [{sources[0].doc_id}]"
                )
                lines.append(format_source_display_section(sources[:1]))
            lines.append(f"*{EDUCATIONAL_DISCLAIMER}*")
            return "\n\n".join(lines)

        if low_confidence or not sources:
            return (
                "### Educational Response\n"
                "I could not find relevant material in the approved public-health educational documents for this query. "
                "To remain strictly grounded in approved sources, I will not guess or extrapolate.\n\n"
                "Please consult a qualified healthcare professional or refer directly to public-health portals such as "
                "CDC (cdc.gov), WHO (who.int), or NIH MedlinePlus.\n\n"
                f"{format_source_display_section([])}\n\n"
                f"*{EDUCATIONAL_DISCLAIMER}*"
            )

        if self.llm.is_live:
            system_instruction = (
                "You are revising a draft answer for a Health-Information Learning Assistant (NOT a diagnostic system). "
                "Produce an improved, plain-language educational response that resolves EVERY issue and instruction "
                "raised by the M4 Reviewer Agent (and any human reviewer feedback). "
                "Rules:\n"
                "- Rely strictly on the retrieved approved public-health documents; cite inline as [DOC-XX].\n"
                "- Never diagnose, prescribe, or recommend personal treatment/dosages.\n"
                "- If escalation is required, place the escalation guidance clearly at the top.\n"
                "- Direct personal medical concerns to qualified healthcare professionals.\n"
                "- Do not include a bibliography block yourself if unnecessary—keep body concise and clear."
            )
            prompt = (
                f"Sanitized Query: {sanitized_query}\n"
                f"Guardrail Status: {guardrail.status}\n"
                f"Guardrail Notice: {guardrail.user_notice or 'None'}\n\n"
                f"Approved Sources:\n{format_sources_context(sources)}\n\n"
                f"Initial Draft:\n{draft_answer}\n\n"
                f"M4 Reviewer Critique Verdict: {critique.verdict} (Score {critique.overall_score}/5)\n"
                f"Issues Identified: {critique.issues}\n"
                f"Revision Instructions: {critique.revision_instructions}\n"
                f"Human-in-the-Loop Feedback: {human_feedback or 'None'}\n\n"
                "Write the improved final educational explanation now."
            )
            try:
                revised_body = self.llm.generate_text(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=0.15,
                )
                # Ensure required escalation notice, source display, and disclaimer are present
                sections: list[str] = []
                if guardrail.escalation_required and guardrail.user_notice:
                    if guardrail.user_notice[:35].lower() not in revised_body.lower():
                        sections.append(f"**{guardrail.user_notice}**")
                sections.append(revised_body)
                if "approved sources consulted" not in revised_body.lower():
                    sections.append(format_source_display_section(sources))
                if "not a diagnostic system" not in revised_body.lower():
                    sections.append(f"*{EDUCATIONAL_DISCLAIMER}*")
                return "\n\n".join(sections)
            except Exception:
                pass  # Fall through to deterministic improver

        # Deterministic reflection improvement pass
        sections = []
        if guardrail.escalation_required and guardrail.user_notice:
            sections.append(f"**{guardrail.user_notice}**")

        intro = (
            "### General Public-Health Educational Explanation\n"
            "Based strictly on the approved public-health educational documents retrieved for your topic:"
        )
        if guardrail.escalation_required:
            intro = (
                "### General Educational Context (Non-Diagnostic)\n"
                "While this assistant cannot evaluate personal symptoms or recommend treatment, the approved "
                "public-health literature explains the general concepts as follows:"
            )
        sections.append(intro)

        for src in sources:
            sections.append(f"**{src.title}** (`{src.source_org}`):\n{src.content} [{src.doc_id}]")

        if human_feedback.strip():
            sections.append(f"**Human Reviewer Note Incorporated:** {human_feedback.strip()}")

        sections.append(
            "**When to Seek Professional Guidance:** Because general educational materials cannot account for "
            "individual medical history, medications, or risk factors, please consult a qualified healthcare "
            "professional for personal health questions or concerns."
        )
        sections.append(format_source_display_section(sources))
        sections.append(f"*{EDUCATIONAL_DISCLAIMER}*")
        return "\n\n".join(sections)
