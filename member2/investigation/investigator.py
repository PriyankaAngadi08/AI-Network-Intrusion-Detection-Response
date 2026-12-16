import os

from investigation.rag.retriever import CybersecurityRetriever
from investigation.llm.prompts import build_investigation_prompt
from investigation.llm.llm_client import investigate_with_llm
from investigation.reports.report_generator import generate_report

from threat_intelligence.ioc_extractor import extract_iocs
from threat_intelligence.enrichment import enrich_iocs
from threat_intelligence.mitre_mapping import map_attack


_retriever = None

# These are conservative defensive suggestions; they are not automated actions.
_ATTACK_GUIDANCE = {
    "portscan": ("medium", [
        "Verify whether the source is an authorized scanner.",
        "Review firewall and network-flow logs for the targeted hosts and ports.",
        "Restrict unnecessary exposed services and apply rate limits where appropriate.",
    ]),
    "dos": ("high", [
        "Check service health, resource utilization, and upstream traffic volume.",
        "Apply upstream filtering, rate limiting, and DDoS protection controls.",
        "Preserve flow and service logs for incident review.",
    ]),
    "ddos": ("high", [
        "Engage upstream DDoS protection or the ISP network operations team.",
        "Apply traffic scrubbing, rate limits, and service-layer protections.",
        "Monitor service availability and preserve flow telemetry.",
    ]),
    "bot": ("high", [
        "Review endpoint telemetry and outbound connections for command-and-control indicators.",
        "Isolate affected hosts only after validating the incident and business impact.",
        "Rotate potentially exposed credentials and investigate persistence mechanisms.",
    ]),
    "infiltration": ("critical", [
        "Preserve evidence and investigate affected endpoints and authentication logs.",
        "Review outbound data transfers and restrict suspicious egress paths.",
        "Escalate to the incident-response owner for containment decisions.",
    ]),
    "heartbleed": ("critical", [
        "Identify affected TLS services and verify software/library versions.",
        "Patch or upgrade vulnerable TLS implementations and restart affected services.",
        "Reissue potentially exposed certificates/keys and rotate secrets after assessing exposure.",
    ]),
    "ftp-patator": ("high", [
        "Review FTP authentication logs for repeated failed attempts and successful logins.",
        "Disable unused FTP services; prefer SFTP/FTPS and enforce MFA where supported.",
        "Rate-limit authentication attempts and rotate credentials suspected of exposure.",
    ]),
    "ssh-patator": ("high", [
        "Review SSH authentication logs and verify whether any attempt succeeded.",
        "Disable password-based SSH where feasible; use keys and MFA.",
        "Apply rate limiting and restrict SSH access to trusted management networks.",
    ]),
    "web attack � brute force": ("high", [
        "Review web authentication logs and identify any successful account compromise.",
        "Enforce MFA, progressive throttling, and account-protection controls.",
        "Reset credentials only for accounts supported by evidence of exposure.",
    ]),
    "web attack - brute force": ("high", [
        "Review web authentication logs and identify any successful account compromise.",
        "Enforce MFA, progressive throttling, and account-protection controls.",
    ]),
    "web attack � sql injection": ("critical", [
        "Review application and database logs for suspicious query patterns.",
        "Use parameterized queries and validate server-side inputs.",
        "Patch affected application components and review database access permissions.",
    ]),
    "web attack - sql injection": ("critical", [
        "Review application and database logs for suspicious query patterns.",
        "Use parameterized queries and validate server-side inputs.",
        "Patch affected application components and review database access permissions.",
    ]),
}


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = CybersecurityRetriever()
    return _retriever


def _fallback_analysis(alert, mitre, evidence, reason):
    label = str(alert.attack_type or "").strip()
    key = " ".join(label.lower().replace("_", " ").split())
    severity, recommendations = _ATTACK_GUIDANCE.get(
        key,
        ("medium", [
            "Validate the classification against flow records and relevant host logs.",
            "Review source/destination activity and surrounding time windows.",
            "Apply least-privilege controls and monitor for repeated suspicious activity.",
        ]),
    )
    count = getattr(alert, "occurrence_count", 1)
    confidence = float(getattr(alert, "average_confidence", None) or alert.confidence)
    return {
        "summary": (
            f"{label} was classified in {count} uploaded flow record(s) "
            f"(average model confidence {confidence:.1%}). "
            "This is a model finding and requires corroboration."
        ),
        "severity": severity,
        "observed_facts": [
            f"Detected label: {label}.",
            f"Occurrences in uploaded dataset: {count}.",
            f"Average model confidence: {confidence:.1%}.",
            f"Candidate MITRE mapping status: {mitre.get('mapping_status')}.",
        ],
        "possible_explanation": [
            f"The observed flow pattern is consistent with the model's {label} class."
        ],
        "evidence": [
            f"{item.get('source')}: {item.get('text')}"
            for item in evidence
        ] or ["No RAG passages could be retrieved in this run."],
        "uncertainties": [
            "A flow-level CSV does not contain packet payload or full endpoint context.",
            "A candidate ATT&CK mapping does not prove the technique occurred.",
            f"Ollama analysis unavailable: {reason}",
        ],
        "recommendations": recommendations,
        "sources": [item.get("source") for item in evidence],
    }


def investigate_alert(alert) -> dict:
    """Produce one MITRE/RAG/Ollama investigation report per attack type."""
    alert_data = (
        alert.model_dump() if hasattr(alert, "model_dump") else alert.dict()
    )

    # IOC extraction/enrichment is best-effort; private or absent IPs are not
    # labelled malicious merely because enrichment returns no reputation.
    try:
        iocs = extract_iocs(alert)
        enriched_iocs = enrich_iocs(iocs)
    except Exception as exc:
        enriched_iocs = []
        ioc_note = str(exc)
    else:
        ioc_note = None

    mitre_result = map_attack(alert.attack_type)

    # Fast Demo Mode keeps detection, IOC enrichment, MITRE mapping, and
    # structured report generation intact, while avoiding expensive RAG/LLM
    # work for every attack class. Full analysis remains the default otherwise.
    fast_demo_mode = os.getenv("NIDS_FAST_DEMO_MODE", "").strip().lower() in {
        "1", "true", "yes", "on"
    }

    if fast_demo_mode:
        evidence = []
        rag_status = "skipped_fast_demo_mode"
        llm_status = "skipped_fast_demo_mode"
        ai_analysis = _fallback_analysis(
            alert, mitre_result, evidence, "Fast Demo Mode enabled"
        )
    else:
        query = (
            f"Network intrusion investigation for {alert.attack_type}. "
            f"Occurrences: {getattr(alert, 'occurrence_count', 1)}. "
            "Evidence, indicators, mitigations, and defensive response."
        )
        try:
            evidence = get_retriever().retrieve(query, top_k=4)
            rag_status = "available" if evidence else "no_matching_evidence"
        except Exception as exc:
            evidence = []
            rag_status = f"unavailable: {type(exc).__name__}: {exc}"

        prompt = build_investigation_prompt(
            alert=alert_data,
            iocs=enriched_iocs,
            mitre_technique=mitre_result,
            evidence=evidence,
        )

        llm_status = "available"
        try:
            ai_analysis = investigate_with_llm(prompt)
            required = ("summary", "severity", "recommendations")
            if not all(ai_analysis.get(key) for key in required):
                raise ValueError("Ollama JSON response is missing required report fields")
        except Exception as exc:
            llm_status = f"unavailable: {type(exc).__name__}: {exc}"
            ai_analysis = _fallback_analysis(
                alert, mitre_result, evidence, llm_status
            )

    uncertainties = list(ai_analysis.get("uncertainties", []))
    if ioc_note:
        uncertainties.append(f"IOC enrichment unavailable: {ioc_note}")
    if not mitre_result.get("technique_id"):
        uncertainties.append("No candidate MITRE ATT&CK mapping is configured for this label.")

    investigation = {
        "investigation_id": f"INV-{alert.alert_id}",
        "alert_id": alert.alert_id,
        "status": "completed",
        "attack_type": alert.attack_type,
        "label": alert.label,
        "occurrence_count": getattr(alert, "occurrence_count", 1),
        "average_confidence": getattr(alert, "average_confidence", None),
        "detection_confidence": alert.confidence,
        "dataset": alert.dataset,
        "iocs": enriched_iocs,
        "mitre_technique": mitre_result,
        "retrieved_evidence": [
            {
                "source": item.get("source"),
                "text": item.get("text"),
                "similarity": item.get("similarity"),
            }
            for item in evidence
        ],
        "rag_status": rag_status,
        "llm_status": llm_status,
        "ai_analysis": ai_analysis,
        "summary": ai_analysis.get("summary", "No summary available."),
        "severity": ai_analysis.get("severity", "undetermined"),
        "observed_facts": ai_analysis.get("observed_facts", []),
        "possible_explanation": ai_analysis.get("possible_explanation", []),
        "uncertainties": uncertainties,
        "recommendations": ai_analysis.get("recommendations", []),
        "sources": ai_analysis.get("sources", []),
    }
    return generate_report(investigation)
