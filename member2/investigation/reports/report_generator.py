from datetime import datetime, timezone


def generate_report(investigation: dict) -> dict:
    """Validate and format a per-attack investigation report."""
    for field in ("investigation_id", "alert_id", "status"):
        if not investigation.get(field):
            raise ValueError(f"Missing required field: {field}")

    ai = investigation.get("ai_analysis", {})
    return {
        "investigation_id": investigation["investigation_id"],
        "alert_id": investigation["alert_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": investigation["status"],
        "attack_type": investigation.get("attack_type"),
        "label": investigation.get("label"),
        "occurrence_count": investigation.get("occurrence_count", 1),
        "average_confidence": investigation.get("average_confidence"),
        "detection_confidence": investigation.get("detection_confidence"),
        "dataset": investigation.get("dataset"),
        "severity": investigation.get("severity", ai.get("severity", "undetermined")),
        "summary": investigation.get("summary", "No summary available."),
        "observed_facts": investigation.get("observed_facts", ai.get("observed_facts", [])),
        "possible_explanation": investigation.get("possible_explanation", ai.get("possible_explanation", [])),
        "iocs": investigation.get("iocs", []),
        "mitre_technique": investigation.get("mitre_technique", {}),
        "evidence": investigation.get("retrieved_evidence", []),
        "rag_status": investigation.get("rag_status", "unknown"),
        "llm_status": investigation.get("llm_status", "unknown"),
        "uncertainties": investigation.get("uncertainties", ai.get("uncertainties", [])),
        "recommendations": investigation.get("recommendations", ai.get("recommendations", [])),
        "sources": investigation.get("sources", ai.get("sources", [])),
    }
