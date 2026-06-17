from __future__ import annotations

from typing import Any, TypedDict


class HelpdeskState(TypedDict, total=False):
    user_request: str
    task_type: str
    task_confidence: float
    classifier_reason: str
    needs_tool: bool
    suggested_tool: str
    search_terms: str
    planner_objective: str
    planner_action: str
    response_style: str
    tool_name: str
    retrieved_context: list[dict[str, Any]]
    evidence_summary: str
    draft_response: str
    validation_passed: bool
    validation_feedback: str
    missing_elements: list[str]
    retry_count: int
    risk_level: str
    risk_reason: str
    route_to_human: bool
    human_review_required: bool
    final_response: str
    trace: list[str]
    raw_classification: dict[str, Any]
