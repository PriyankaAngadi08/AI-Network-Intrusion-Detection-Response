# CIC-IDS2017 attack investigation playbook

This project-owned reference is general defensive guidance for interpreting CIC-IDS2017 flow labels. A predicted label is a detector output, not independent confirmation of compromise. Correlate it with packet capture, host telemetry, firewall logs, application logs, and the relevant time window.

## DoS / DDoS variants
Indicators to review: high packet or byte rates, repeated flows to a service, connection rates, service availability, upstream bandwidth, and resource utilization. A flow-only CSV does not establish business impact or prove that a service became unavailable.

Defensive actions to consider: upstream DDoS protection, provider coordination, traffic scrubbing, rate limiting, service-layer protections, capacity monitoring, and preserving flow telemetry.

## PortScan
Indicators to review: one source contacting many destination ports or hosts, connection outcomes, timing, and whether the source is an authorized scanner. Scanning alone does not establish a successful intrusion.

Defensive actions to consider: verify authorized scanning, restrict unnecessary exposed services, review firewall logs, alert on repeated unexpected probes, and maintain an inventory of reachable services.

## FTP-Patator / SSH-Patator / Web Attack Brute Force
Indicators to review: repeated authentication failures, account targeting, source distribution, successful logins after failures, and authentication logs. Flow data may show connection patterns but not credentials or authentication outcomes.

Defensive actions to consider: MFA, strong authentication, rate limiting, disabling unused services, SSH keys, restricting management access, and reviewing successful logins before rotating credentials.

## Web Attack SQL Injection / XSS
Indicators to review: web server and WAF logs, request paths and parameters, application errors, database activity, and endpoint telemetry. Flow features alone do not prove a specific payload or data access.

Defensive actions to consider: parameterized database queries, server-side input validation, secure output encoding, patching, least-privilege database access, and application security testing.

## Bot
Indicators to review: periodic outbound connections, unusual DNS or HTTP destinations, endpoint processes, persistence indicators, and network egress. A Bot class prediction alone does not establish command-and-control.

Defensive actions to consider: inspect endpoint telemetry, validate destinations, restrict unnecessary outbound traffic, isolate only after corroboration, and preserve forensic evidence.

## Infiltration
Indicators to review: unusual lateral connections, authentication events, endpoint process activity, privilege changes, and unexpected outbound transfers. A flow classifier cannot establish the initial access path or confirm data exfiltration.

Defensive actions to consider: preserve evidence, review affected endpoints, investigate authentication and egress logs, and escalate containment decisions to the incident-response owner.

## Heartbleed
Indicators to review: TLS service software/library versions, exposure of vulnerable services, patch status, and evidence of potentially exposed memory or credentials. The CIC label is a dataset class and does not confirm that a real server is currently vulnerable.

Defensive actions to consider: identify affected TLS services, patch or upgrade vulnerable implementations, restart affected services, assess certificate/key exposure, and rotate secrets where exposure is plausible.

## MITRE ATT&CK mapping note
Technique identifiers shown in this application are candidate mappings based on the flow label. Validate them against system, identity, application, and packet-level evidence before recording them as confirmed ATT&CK behavior.
