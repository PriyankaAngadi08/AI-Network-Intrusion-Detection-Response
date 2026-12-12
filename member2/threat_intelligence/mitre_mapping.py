"""Candidate MITRE ATT&CK mappings for CIC-IDS2017 labels.

These mappings are hypotheses for investigation, not proof of an ATT&CK
technique. Validate with host/network evidence before asserting them.
"""

_MAPPINGS = {
    "portscan": ("T1046", "Network Service Discovery", "Discovery"),
    "dos": ("T1498", "Network Denial of Service", "Impact"),
    "dos goldeneye": ("T1498.001", "Direct Network Flood", "Impact"),
    "dos hulk": ("T1498.001", "Direct Network Flood", "Impact"),
    "dos slowhttptest": ("T1499.003", "Application Exhaustion Flood", "Impact"),
    "dos slowloris": ("T1499.003", "Application Exhaustion Flood", "Impact"),
    "ddos": ("T1498", "Network Denial of Service", "Impact"),
    "ftp-patator": ("T1110.001", "Password Guessing", "Credential Access"),
    "ssh-patator": ("T1110.001", "Password Guessing", "Credential Access"),
    "web attack � brute force": ("T1110.001", "Password Guessing", "Credential Access"),
    "web attack - brute force": ("T1110.001", "Password Guessing", "Credential Access"),
    "web attack � sql injection": ("T1190", "Exploit Public-Facing Application", "Initial Access"),
    "web attack - sql injection": ("T1190", "Exploit Public-Facing Application", "Initial Access"),
    "web attack � xss": ("T1059.007", "JavaScript", "Execution"),
    "web attack - xss": ("T1059.007", "JavaScript", "Execution"),
    "heartbleed": ("T1190", "Exploit Public-Facing Application", "Initial Access"),
    "bot": ("T1071", "Application Layer Protocol", "Command and Control"),
    "infiltration": ("T1041", "Exfiltration Over C2 Channel", "Exfiltration"),
}


def map_attack(attack_type: str) -> dict:
    """Return a cautious candidate mapping for a model/dataset label."""
    label = str(attack_type or "").strip()
    key = " ".join(label.lower().replace("_", " ").split())
    mapping = _MAPPINGS.get(key)

    if not mapping:
        return {
            "technique_id": None,
            "technique_name": None,
            "tactic": None,
            "matched_attack_type": label,
            "mapping_status": "unmapped",
            "reason": "No reliable candidate mapping is configured for this label.",
        }

    technique_id, technique_name, tactic = mapping
    return {
        "technique_id": technique_id,
        "technique_name": technique_name,
        "tactic": tactic,
        "matched_attack_type": label,
        "mapping_status": "candidate",
        "validation_note": "Candidate mapping only; corroborate with flow and endpoint evidence.",
    }
