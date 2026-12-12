"""M1 Human-in-the-Loop (HITL) review and privacy-safe audit logging using Pandas."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
import pandas as pd

from src.schemas import AssistantResult, HITLAction


AUDIT_COLUMNS = [
    "interaction_id",
    "timestamp_utc",
    "guardrail_status",
    "escalation_required",
    "phi_detected",
    "low_retrieval_confidence",
    "sources_cited",
    "critique_verdict",
    "critique_score",
    "hitl_status",
    "hitl_note",
    "execution_mode",
]


def _resolve_writable_audit_path(audit_csv_path: str | Path) -> Path:
    """Use requested path when writable; fall back to system temp dir on read-only serverless hosts."""
    if os.getenv("VERCEL"):
        return Path(tempfile.gettempdir()) / "healthcare_assistant_audit_log.csv"
    path = Path(audit_csv_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    except OSError:
        return Path(tempfile.gettempdir()) / "healthcare_assistant_audit_log.csv"


def log_hitl_decision(
    result: AssistantResult,
    action: HITLAction,
    reviewer_note: str = "",
    audit_csv_path: str | Path = "data/audit_log.csv",
) -> pd.DataFrame:
    """Record or update an M1 Human-in-the-Loop review decision without storing any PII/PHI."""
    result.hitl_status = action
    result.hitl_note = reviewer_note.strip()

    path = _resolve_writable_audit_path(audit_csv_path)

    if path.exists():
        df = pd.read_csv(path)
    else:
        df = pd.DataFrame(columns=AUDIT_COLUMNS)

    new_row = {
        "interaction_id": result.interaction_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "guardrail_status": result.guardrail.status,
        "escalation_required": bool(result.guardrail.escalation_required),
        "phi_detected": bool(result.guardrail.phi_detected),
        "low_retrieval_confidence": bool(result.low_retrieval_confidence),
        "sources_cited": ";".join(s.doc_id for s in result.retrieved_sources),
        "critique_verdict": result.critique.verdict,
        "critique_score": int(result.critique.overall_score),
        "hitl_status": action,
        "hitl_note": reviewer_note.strip(),
        "execution_mode": result.execution_mode,
    }

    if not df.empty and result.interaction_id in df["interaction_id"].values:
        for col, val in new_row.items():
            df.loc[df["interaction_id"] == result.interaction_id, col] = val
    else:
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    try:
        df.to_csv(path, index=False)
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "healthcare_assistant_audit_log.csv"
        df.to_csv(fallback, index=False)
    return df
