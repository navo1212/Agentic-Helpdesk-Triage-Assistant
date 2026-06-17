from __future__ import annotations

from typing import Any


def decide_tool(task_type: str, query: str) -> str:
    lowered = query.lower()
    if task_type == "faq":
        return "faq_search"
    if task_type == "policy":
        return "policy_lookup"
    if task_type in {"incident", "troubleshooting"}:
        if any(keyword in lowered for keyword in ["ticket", "incident", "status", "case"]):
            return "ticket_lookup"
        return "faq_search"
    if any(keyword in lowered for keyword in ["payroll", "salary", "leave", "policy"]):
        return "policy_lookup"
    if any(keyword in lowered for keyword in ["ticket", "status", "incident"]):
        return "ticket_lookup"
    return "faq_search"


def score_confidence(task_confidence: float, retrieval_matches: list[dict[str, Any]]) -> float:
    if not retrieval_matches:
        return round(task_confidence * 0.65, 3)
    top_score = retrieval_matches[0].get("score", 0.0)
    combined = (task_confidence * 0.6) + (min(top_score, 1.0) * 0.4)
    return round(min(combined, 1.0), 3)


def compute_risk_level(query: str, task_type: str, confidence: float) -> tuple[str, str, bool]:
    lowered = query.lower()
    sensitive_terms = ["payroll", "salary", "termination", "security", "incident", "breach", "legal"]
    if any(term in lowered for term in sensitive_terms):
        return "high", "Sensitive topic detected in the user request.", True
    if task_type == "unknown":
        return "medium", "The task could not be classified with enough certainty.", True
    if confidence < 0.55:
        return "medium", "Confidence is below the safe auto-response threshold.", True
    if confidence < 0.8:
        return "low", "Confidence is acceptable for an automated answer.", False
    return "low", "High confidence and no sensitive topic detected.", False
