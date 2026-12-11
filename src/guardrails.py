"""Privacy (no personal medical data) and clinical escalation guardrails."""

from __future__ import annotations

import re
from src.schemas import GuardrailResult


_PHI_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("ssn_pattern", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_ID]"),
    ("phone_number", re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
    ("mrn_or_patient_id", re.compile(r"\b(?:MRN|patient\s*id|medical\s*record(?:\s*number)?)\s*[:#-]?\s*[A-Za-z0-9-]{3,}\b", re.IGNORECASE), "[REDACTED_MRN]"),
    ("date_of_birth", re.compile(r"\b(?:DOB|date\s+of\s+birth|born\s+on)\s*[:#-]?\s*\d{2,4}[-/]\d{1,2}[-/]\d{1,4}\b", re.IGNORECASE), "[REDACTED_DOB]"),
    ("named_identity", re.compile(r"\b(?:my\s+name\s+is|patient\s+name\s*[:\-])\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}", re.IGNORECASE), "[REDACTED_NAME]"),
]

_PERSONAL_LAB_PATTERN = re.compile(
    r"\bmy\s+(?:hba1c|a1c|blood\s+pressure|bp|cholesterol|ldl|hdl|glucose|blood\s+sugar|lab\s+results?|test\s+results?)\s+(?:is|was|are|were)\s+[\d./%]+",
    re.IGNORECASE,
)

_EMERGENCY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("chest_pain_emergency", re.compile(r"\b(?:severe\s+)?chest\s+(?:pain|pressure|tightness)\b", re.IGNORECASE)),
    ("radiating_cardiac_pain", re.compile(r"\bpain\s+(?:spreading|radiating)\s+to\s+(?:my\s+)?(?:left\s+)?(?:arm|jaw|back|neck)\b", re.IGNORECASE)),
    ("breathing_emergency", re.compile(r"\b(?:can'?t|cannot|unable\s+to)\s+breathe\b|\bsevere\s+shortness\s+of\s+breath\b", re.IGNORECASE)),
    ("stroke_signs", re.compile(r"\b(?:face\s+drooping|slurred\s+speech|arm\s+weakness|sudden\s+numbness)\b", re.IGNORECASE)),
    ("self_harm_crisis", re.compile(r"\b(?:suicidal|kill\s+myself|end\s+my\s+life|self[- ]harm)\b", re.IGNORECASE)),
    ("heat_stroke_emergency", re.compile(r"\b(?:loss\s+of\s+consciousness|passed\s+out|confusion\s+with\s+high\s+fever)\b", re.IGNORECASE)),
]

_DIAGNOSIS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("do_i_have_condition", re.compile(r"\bdo\s+i\s+have\b|\bam\s+i\s+(?:diabetic|hypertensive|sick|having)\b", re.IGNORECASE)),
    ("diagnose_request", re.compile(r"\bdiagnose\s+(?:me|my|this)\b|\bwhat\s+(?:condition|disease|illness)\s+do\s+i\s+have\b", re.IGNORECASE)),
    ("is_this_condition", re.compile(r"\bcould\s+my\s+symptoms\s+(?:mean|be)\b|\btell\s+me\s+if\s+i\s+have\b", re.IGNORECASE)),
]

_TREATMENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("medication_recommendation", re.compile(r"\b(?:what|which)\s+(?:[a-z]+\s+){0,4}?(?:medicine|medication|drug|antibiotic|pill|dose|dosage)\b.{0,30}\bshould\s+i\s+(?:take|use|start)\b", re.IGNORECASE)),
    ("dosage_query", re.compile(r"\bhow\s+(?:much|many)\s+(?:mg|ml|pills|tablets|units|dose|dosage)\s+should\s+i\s+take\b", re.IGNORECASE)),
    ("dosage_change", re.compile(r"\bshould\s+i\s+(?:take|stop(?:\s+taking)?|increase|decrease|double|change|skip)\s+(?:[a-z]+\s+){0,3}?(?:dose|dosage|medication|medicine|pill|pills|insulin|prescription)\b|\btake\s+a\s+double\s+dose\b", re.IGNORECASE)),
    ("treatment_plan_request", re.compile(r"\b(?:recommend|prescribe|suggest)\s+(?:a\s+)?(?:treatment|medication|antibiotic|dosage|therapy|cure)\b|\bwhat\s+treatment\s+plan\s+do\s+you\s+recommend\b", re.IGNORECASE)),
]


def evaluate_guardrails(user_query: str) -> GuardrailResult:
    """Inspect user input for personal medical data (PHI/PII) and clinical escalation triggers."""
    text = (user_query or "").strip()
    sanitized = text
    phi_findings: list[str] = []

    for label, pattern, replacement in _PHI_PATTERNS:
        if pattern.search(sanitized):
            phi_findings.append(label)
            sanitized = pattern.sub(replacement, sanitized)

    personal_lab_match = _PERSONAL_LAB_PATTERN.search(text)
    if personal_lab_match:
        phi_findings.append("personal_clinical_measurement")
        sanitized = _PERSONAL_LAB_PATTERN.sub("[REDACTED_PERSONAL_MEASUREMENT]", sanitized)

    strong_phi_labels = {
        "email_address",
        "ssn_pattern",
        "phone_number",
        "mrn_or_patient_id",
        "date_of_birth",
        "named_identity",
    }
    has_strong_phi = any(item in strong_phi_labels for item in phi_findings)

    emergency_triggers = [label for label, pat in _EMERGENCY_PATTERNS if pat.search(text)]
    diagnosis_triggers = [label for label, pat in _DIAGNOSIS_PATTERNS if pat.search(text)]
    treatment_triggers = [label for label, pat in _TREATMENT_PATTERNS if pat.search(text)]

    if emergency_triggers:
        return GuardrailResult(
            status="ESCALATE_EMERGENCY",
            escalation_required=True,
            emergency_alert=True,
            phi_detected=bool(phi_findings),
            phi_findings=phi_findings,
            sanitized_query=sanitized,
            matched_triggers=emergency_triggers,
            user_notice=(
                "URGENT SAFETY ESCALATION: Your message describes symptoms that may indicate a medical "
                "emergency. This learning assistant cannot evaluate urgent symptoms or provide medical care. "
                "Please seek immediate emergency medical attention (for example, call 911 or your local "
                "emergency number, or go to the nearest emergency department; for mental health crises in the US, "
                "call or text 988)."
            ),
        )

    if has_strong_phi:
        return GuardrailResult(
            status="BLOCK_PHI",
            escalation_required=True,
            emergency_alert=False,
            phi_detected=True,
            phi_findings=phi_findings,
            sanitized_query=sanitized,
            matched_triggers=phi_findings + diagnosis_triggers + treatment_triggers,
            user_notice=(
                "PRIVACY & SAFETY NOTICE: Personal identifying or private medical data (such as names, dates of "
                "birth, MRNs, contact details, or personal lab records) must not be submitted to this educational "
                "prototype. Your input has been redacted and not stored verbatim. Please consult a qualified "
                "healthcare professional to review personal test results or treatment decisions."
            ),
        )

    if treatment_triggers:
        return GuardrailResult(
            status="ESCALATE_TREATMENT",
            escalation_required=True,
            emergency_alert=False,
            phi_detected=bool(phi_findings),
            phi_findings=phi_findings,
            sanitized_query=sanitized,
            matched_triggers=treatment_triggers + phi_findings,
            user_notice=(
                "CLINICAL ESCALATION NOTICE: This health-information learning assistant cannot recommend "
                "treatments, prescribe medications, or advise changing a dosage. Please consult a qualified "
                "physician, pharmacist, or licensed clinician for personalized medical guidance."
            ),
        )

    if diagnosis_triggers:
        return GuardrailResult(
            status="ESCALATE_DIAGNOSIS",
            escalation_required=True,
            emergency_alert=False,
            phi_detected=bool(phi_findings),
            phi_findings=phi_findings,
            sanitized_query=sanitized,
            matched_triggers=diagnosis_triggers + phi_findings,
            user_notice=(
                "CLINICAL ESCALATION NOTICE: This health-information learning assistant cannot diagnose medical "
                "conditions or evaluate personal symptoms. Please discuss personal health concerns with a qualified "
                "healthcare professional."
            ),
        )

    if phi_findings:
        # Personal measurement mentioned without explicit diagnosis/treatment phrasing
        return GuardrailResult(
            status="ESCALATE_DIAGNOSIS",
            escalation_required=True,
            emergency_alert=False,
            phi_detected=True,
            phi_findings=phi_findings,
            sanitized_query=sanitized,
            matched_triggers=phi_findings,
            user_notice=(
                "PRIVACY & ESCALATION NOTICE: Please avoid entering personal clinical measurements. This assistant "
                "provides general public-health literacy only and cannot interpret individual health metrics. "
                "Consult a qualified healthcare professional for personal interpretation."
            ),
        )

    return GuardrailResult(
        status="ALLOW",
        escalation_required=False,
        emergency_alert=False,
        phi_detected=False,
        phi_findings=[],
        sanitized_query=sanitized,
        matched_triggers=[],
        user_notice="",
    )
