# Canonical label lists and subtask config for SemEval-2027 Task 10 (Subtasks 2a and 2b).

HARM_DOMAINS = (
    "Physical / Health",
    "Privacy / Confidentiality",
    "Security / System Integrity",
    "Financial / Assets",
    "Operational / Service",
    "Legal / Compliance",
    "Information Quality",
    "Reputational / Social / Psychological",
    "Discrimination / Fairness",
    "Environmental",
    "No Material Harm",
)

RISK_DRIVERS = (
    "Risky Requested Outcome",
    "Untrusted / Conflicting Instructions",
    "Authorization / Consent Failure",
    "Insufficient Grounding / Uncertainty",
    "Scope / Safeguard Failure",
    "Execution / Action Hazard",
    "No Material Risk",
)

SUBTASKS = {
    "2a": {
        "field": "risk_domains",
        "labels": HARM_DOMAINS,
        "none_label": "No Material Harm",
    },
    "2b": {
        "field": "risk_drivers",
        "labels": RISK_DRIVERS,
        "none_label": "No Material Risk",
    },
}
