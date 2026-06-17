from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


TaskType = Literal["faq", "policy", "troubleshooting", "incident", "account", "unknown"]
ToolName = Literal["faq_search", "policy_lookup", "ticket_lookup", "none"]
RiskLevel = Literal["low", "medium", "high"]


class ClassificationResult(BaseModel):
    task_type: TaskType = Field(description="Primary category of the user request")
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(description="Short justification for the classification")
    needs_tool: bool = Field(description="Whether retrieval or a tool is needed")
    suggested_tool: ToolName = Field(description="Most appropriate retrieval tool")
    search_terms: str = Field(default="", description="Keywords that should be used for retrieval")


class PlanResult(BaseModel):
    objective: str
    next_action: str
    tool_name: ToolName
    response_style: str = "clear and concise"


class ValidationResult(BaseModel):
    passed: bool
    feedback: str
    missing_elements: list[str] = Field(default_factory=list)


class RiskResult(BaseModel):
    risk_level: RiskLevel
    confidence: float = Field(ge=0.0, le=1.0)
    route_to_human: bool
    reason: str
