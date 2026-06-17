from __future__ import annotations

import json
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from .config import get_settings
from .knowledge_base import format_support_context, load_knowledge_base, retrieve_support_context, summarize_matches
from .prompts import CLASSIFIER_PROMPT, GENERATOR_PROMPT, PLANNER_PROMPT, RISK_PROMPT, VALIDATOR_PROMPT
from .schemas import ClassificationResult, PlanResult, RiskResult, ValidationResult
from .state import HelpdeskState
from .tools import compute_risk_level, decide_tool, score_confidence


def _trace(state: HelpdeskState, node_name: str) -> list[str]:
    trace = list(state.get("trace", []))
    trace.append(node_name)
    return trace


def _get_model() -> ChatOpenAI | None:
    if not os.getenv("OPENAI_API_KEY"):
        return None
    settings = get_settings()
    return ChatOpenAI(model=settings.model_name, temperature=settings.temperature)


def _heuristic_classify(query: str) -> ClassificationResult:
    lowered = query.lower()
    if any(term in lowered for term in ["password", "reset", "login", "email"]):
        return ClassificationResult(
            task_type="faq",
            confidence=0.89,
            reason="The request asks for a standard account or FAQ action.",
            needs_tool=True,
            suggested_tool="faq_search",
            search_terms="password reset email login",
        )
    if any(term in lowered for term in ["payroll", "salary", "leave", "attendance"]):
        return ClassificationResult(
            task_type="policy",
            confidence=0.84,
            reason="The request is about HR policy or payroll information.",
            needs_tool=True,
            suggested_tool="policy_lookup",
            search_terms=query,
        )
    if any(term in lowered for term in ["vpn", "wifi", "network", "disconnect", "printer"]):
        return ClassificationResult(
            task_type="troubleshooting",
            confidence=0.82,
            reason="The request describes a technical issue that needs troubleshooting.",
            needs_tool=True,
            suggested_tool="faq_search",
            search_terms=query,
        )
    if any(term in lowered for term in ["ticket", "incident", "status"]):
        return ClassificationResult(
            task_type="incident",
            confidence=0.78,
            reason="The request likely refers to a tracked support case.",
            needs_tool=True,
            suggested_tool="ticket_lookup",
            search_terms=query,
        )
    return ClassificationResult(
        task_type="unknown",
        confidence=0.52,
        reason="The request is ambiguous and needs more context.",
        needs_tool=True,
        suggested_tool="faq_search",
        search_terms=query,
    )


def _llm_classify(model: ChatOpenAI, query: str) -> ClassificationResult:
    classifier = model.with_structured_output(ClassificationResult)
    return classifier.invoke([SystemMessage(content=CLASSIFIER_PROMPT), HumanMessage(content=query)])


def classify_request(state: HelpdeskState) -> HelpdeskState:
    trace = _trace(state, "classifier")
    query = state["user_request"]
    model = _get_model()
    result = _llm_classify(model, query) if model else _heuristic_classify(query)
    return {
        **state,
        "trace": trace,
        "task_type": result.task_type,
        "task_confidence": result.confidence,
        "classifier_reason": result.reason,
        "needs_tool": result.needs_tool,
        "suggested_tool": result.suggested_tool,
        "search_terms": result.search_terms or query,
        "raw_classification": result.model_dump(),
    }


def _llm_plan(model: ChatOpenAI, state: HelpdeskState) -> PlanResult:
    classifier_text = json.dumps(state.get("raw_classification", {}), indent=2)
    planner = model.with_structured_output(PlanResult)
    return planner.invoke(
        [
            SystemMessage(content=PLANNER_PROMPT),
            HumanMessage(content=f"Classification:\n{classifier_text}\nUser request: {state['user_request']}"),
        ]
    )


def plan_request(state: HelpdeskState) -> HelpdeskState:
    trace = _trace(state, "planner")
    model = _get_model()
    if model:
        result = _llm_plan(model, state)
    else:
        tool_name = decide_tool(state.get("task_type", "unknown"), state["user_request"])
        result = PlanResult(
            objective=f"Resolve the {state.get('task_type', 'unknown')} request using support evidence.",
            next_action="Retrieve support information and prepare a grounded response.",
            tool_name=tool_name,
            response_style="clear, concise, and actionable",
        )
    return {
        **state,
        "trace": trace,
        "planner_objective": result.objective,
        "planner_action": result.next_action,
        "tool_name": result.tool_name,
        "response_style": result.response_style,
        "needs_tool": result.tool_name != "none",
    }


def decide_tool_node(state: HelpdeskState) -> HelpdeskState:
    trace = _trace(state, "tool_decision")
    tool_name = state.get("tool_name") or decide_tool(state.get("task_type", "unknown"), state["user_request"])
    return {
        **state,
        "trace": trace,
        "tool_name": tool_name,
        "needs_tool": tool_name != "none",
    }


def execute_tool(state: HelpdeskState) -> HelpdeskState:
    trace = _trace(state, "tool_execution")
    settings = get_settings()
    knowledge_base = load_knowledge_base(settings.data_file)
    query = state.get("search_terms") or state["user_request"]
    matches = retrieve_support_context(query, knowledge_base)
    return {
        **state,
        "trace": trace,
        "retrieved_context": matches,
        "evidence_summary": summarize_matches(matches),
    }


def _compose_fallback_response(state: HelpdeskState) -> str:
    matches = state.get("retrieved_context", [])
    query = state["user_request"]
    if not matches:
        return (
            "I could not find enough support evidence to give a reliable answer. "
            f"Please review the request manually: {query}"
        )

    top = matches[0]
    content = top["content"]
    if top["section"] == "faq":
        return f"{content['answer']}\n\nNext steps: {'; '.join(content['steps'])}"
    if top["section"] == "policy":
        return content["summary"]
    if top["section"] == "ticket":
        return f"Ticket {content['id']} is currently {content['status']} and owned by {content['owner']}. Summary: {content['summary']}"
    return state.get("evidence_summary", "Support evidence retrieved.")


def _llm_generate(model: ChatOpenAI, state: HelpdeskState) -> str:
    context = format_support_context(state.get("retrieved_context", []))
    prompt = (
        f"User request: {state['user_request']}\n"
        f"Task type: {state.get('task_type', 'unknown')}\n"
        f"Planner objective: {state.get('planner_objective', '')}\n"
        f"Response style: {state.get('response_style', 'clear and concise')}\n"
        f"Evidence:\n{context}\n\n"
        "Write a grounded response that only uses the evidence above."
    )
    response = model.invoke([SystemMessage(content=GENERATOR_PROMPT), HumanMessage(content=prompt)])
    return str(response.content)


def generate_response(state: HelpdeskState) -> HelpdeskState:
    trace = _trace(state, "response_generation")
    model = _get_model()
    draft = _llm_generate(model, state) if model else _compose_fallback_response(state)
    return {
        **state,
        "trace": trace,
        "draft_response": draft,
    }


def _validate_response_text(state: HelpdeskState) -> ValidationResult:
    draft = state.get("draft_response", "").strip()
    missing: list[str] = []
    if len(draft) < 40:
        missing.append("Response is too short to be useful.")
    if "could not find" in draft.lower() and state.get("retrieved_context"):
        missing.append("Response says evidence is missing even though evidence was retrieved.")
    if state.get("needs_tool") and not state.get("retrieved_context"):
        missing.append("No support context was retrieved for a request that needed retrieval.")
    if any(term in state.get("user_request", "").lower() for term in ["payroll", "salary", "security", "legal"]):
        if "review" not in draft.lower() and "human" not in draft.lower():
            missing.append("Sensitive requests should mention review or escalation.")
    passed = len(missing) == 0
    feedback = "Draft is grounded and complete." if passed else " ".join(missing)
    return ValidationResult(passed=passed, feedback=feedback, missing_elements=missing)


def validate_response(state: HelpdeskState) -> HelpdeskState:
    trace = _trace(state, "validation")
    model = _get_model()
    if model:
        validator = model.with_structured_output(ValidationResult)
        result = validator.invoke(
            [
                SystemMessage(content=VALIDATOR_PROMPT),
                HumanMessage(
                    content=(
                        f"User request: {state['user_request']}\nDraft: {state.get('draft_response', '')}\n"
                        f"Context: {format_support_context(state.get('retrieved_context', []))}"
                    )
                ),
            ]
        )
    else:
        result = _validate_response_text(state)
    return {
        **state,
        "trace": trace,
        "validation_passed": result.passed,
        "validation_feedback": result.feedback,
        "missing_elements": result.missing_elements,
    }


def route_after_validation(state: HelpdeskState) -> str:
    settings = get_settings()
    if state.get("validation_passed"):
        return "risk_check"
    if state.get("retry_count", 0) < settings.max_retries:
        return "retry"
    return "human_review"


def retry_feedback(state: HelpdeskState) -> HelpdeskState:
    retry_count = state.get("retry_count", 0) + 1
    return {
        **state,
        "retry_count": retry_count,
        "response_style": f"{state.get('response_style', 'clear and concise')}; fix: {state.get('validation_feedback', '')}",
    }


def risk_check(state: HelpdeskState) -> HelpdeskState:
    trace = _trace(state, "risk_check")
    confidence = score_confidence(state.get("task_confidence", 0.0), state.get("retrieved_context", []))
    risk_level, risk_reason, route_to_human = compute_risk_level(
        state["user_request"],
        state.get("task_type", "unknown"),
        confidence,
    )
    model = _get_model()
    if model:
        reviewer = model.with_structured_output(RiskResult)
        reviewed = reviewer.invoke(
            [
                SystemMessage(content=RISK_PROMPT),
                HumanMessage(
                    content=(
                        f"Request: {state['user_request']}\nConfidence: {confidence}\n"
                        f"Validation: {state.get('validation_feedback', '')}\n"
                        f"Draft: {state.get('draft_response', '')}"
                    )
                ),
            ]
        )
        risk_level = reviewed.risk_level
        route_to_human = reviewed.route_to_human
        risk_reason = reviewed.reason
        confidence = reviewed.confidence
    return {
        **state,
        "trace": trace,
        "risk_level": risk_level,
        "risk_reason": risk_reason,
        "route_to_human": route_to_human,
        "human_review_required": route_to_human,
        "task_confidence": confidence,
    }


def human_review(state: HelpdeskState) -> HelpdeskState:
    trace = _trace(state, "human_review")
    summary = (
        "This request has been routed to human review.\n"
        f"Reason: {state.get('risk_reason', 'Low confidence or sensitive topic.')}\n"
        f"Validation feedback: {state.get('validation_feedback', 'N/A')}\n"
        f"User request: {state['user_request']}"
    )
    return {
        **state,
        "trace": trace,
        "human_review_required": True,
        "final_response": summary,
    }


def finalize_response(state: HelpdeskState) -> HelpdeskState:
    trace = _trace(state, "final_response")
    final_response = state.get("draft_response", "")
    if state.get("human_review_required"):
        final_response = state.get("final_response", final_response)
    return {
        **state,
        "trace": trace,
        "final_response": final_response,
    }


def _tool_needed(state: HelpdeskState) -> str:
    return "execute_tool" if state.get("needs_tool", True) else "generate_response"


def _risk_route(state: HelpdeskState) -> str:
    return "human_review" if state.get("human_review_required") else "finalize"


def build_graph():
    workflow = StateGraph(HelpdeskState)
    workflow.add_node("classifier", classify_request)
    workflow.add_node("planner", plan_request)
    workflow.add_node("tool_decision", decide_tool_node)
    workflow.add_node("execute_tool", execute_tool)
    workflow.add_node("generate_response", generate_response)
    workflow.add_node("validate_response", validate_response)
    workflow.add_node("retry_feedback", retry_feedback)
    workflow.add_node("risk_check", risk_check)
    workflow.add_node("human_review", human_review)
    workflow.add_node("finalize", finalize_response)

    workflow.set_entry_point("classifier")
    workflow.add_edge("classifier", "planner")
    workflow.add_edge("planner", "tool_decision")
    workflow.add_conditional_edges("tool_decision", _tool_needed, {"execute_tool": "execute_tool", "generate_response": "generate_response"})
    workflow.add_edge("execute_tool", "generate_response")
    workflow.add_edge("generate_response", "validate_response")
    workflow.add_conditional_edges(
        "validate_response",
        route_after_validation,
        {
            "retry": "retry_feedback",
            "risk_check": "risk_check",
            "human_review": "human_review",
        },
    )
    workflow.add_edge("retry_feedback", "generate_response")
    workflow.add_conditional_edges("risk_check", _risk_route, {"human_review": "human_review", "finalize": "finalize"})
    workflow.add_edge("human_review", "finalize")
    workflow.add_edge("finalize", END)
    return workflow.compile()


def run_helpdesk_workflow(user_request: str) -> HelpdeskState:
    app = build_graph()
    initial_state: HelpdeskState = {
        "user_request": user_request,
        "retry_count": 0,
        "trace": [],
        "retrieved_context": [],
        "missing_elements": [],
        "human_review_required": False,
    }
    return app.invoke(initial_state)
