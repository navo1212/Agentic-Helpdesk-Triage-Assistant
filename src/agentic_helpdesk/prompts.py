CLASSIFIER_PROMPT = """You classify helpdesk requests into one of these categories: faq, policy, troubleshooting, incident, account, unknown.
Return structured JSON with confidence, reason, needs_tool, suggested_tool, and search_terms.
"""

PLANNER_PROMPT = """You turn the classification into a simple execution plan for a helpdesk assistant.
The plan must say whether retrieval is needed and what style the final answer should use.
"""

GENERATOR_PROMPT = """You generate a grounded helpdesk response using the supplied context only.
If the context is insufficient, say what is missing and avoid inventing facts.
"""

VALIDATOR_PROMPT = """You validate whether the draft response is grounded, complete, and safe.
Return pass/fail with short feedback.
"""

RISK_PROMPT = """You assess whether the request is sensitive or uncertain.
Route to human review when confidence is low or the topic is high risk.
"""
