# Agentic Helpdesk Triage Assistant

This project is a LangGraph-based agentic AI workflow for IT helpdesk support. It satisfies the assignment requirements for task classification, planning, tool use, validation, retry logic, confidence-based decision making, and human review routing.

## Why this project fits

The system does more than answer like a chatbot. It:

1. Understands the user request.
2. Classifies the task.
3. Plans the next action.
4. Decides whether a tool or data lookup is needed.
5. Retrieves support knowledge from local data.
6. Generates a draft response.
7. Validates the draft before returning it.
8. Retries when validation fails.
9. Checks risk and confidence.
10. Routes risky or low-confidence requests to human review.

## Workflow diagram

See [docs/workflow.md](docs/workflow.md) for the Mermaid diagram.

## Project structure

```text
final project_1/
  data/
    knowledge_base.json
  docs/
    workflow.md
  src/
    agentic_helpdesk/
      __init__.py
      __main__.py
      cli.py
      config.py
      graph.py
      knowledge_base.py
      prompts.py
      schemas.py
      state.py
      tools.py
  pyproject.toml
  README.md
```

## Setup

1. Create and activate a virtual environment.
2. Install the package in editable mode:

```bash
python -m pip install -e .
```

3. Copy `.env.example` to `.env` and add your OpenAI API key if you want LLM-backed responses.

## Run

Use the CLI:

```bash
helpdesk-assistant "My laptop cannot connect to Wi-Fi"
```

Or run the module directly:

```bash
python -m agentic_helpdesk.cli "How do I reset my email password?"
```

To show multiple demo cases:

```bash
python -m agentic_helpdesk.cli --demo
```

## Example inputs and outputs

### Example 1

Input: `How do I reset my email password?`

Expected behavior: The system classifies this as a FAQ request, retrieves the password reset article, validates the answer, and returns a direct response.

### Example 2

Input: `My payroll for this month is missing.`

Expected behavior: The system retrieves payroll policy information, checks risk because payroll is sensitive, and may route to human review if confidence is low.

### Example 3

Input: `I cannot access VPN after changing my laptop.`

Expected behavior: The assistant searches troubleshooting guidance, drafts a fix, validates the draft, and retries if the answer is incomplete.

### Example 4

Input: `The system crashed when I clicked the payment button.`

Expected behavior: The assistant marks the request high risk, summarizes the incident, and routes it to human review.

## Implementation notes

The graph is implemented in [src/agentic_helpdesk/graph.py](src/agentic_helpdesk/graph.py). It includes the required nodes:

- Classifier node
- Planner node
- Tool decision node
- Tool execution node
- Response generation node
- Validation node
- Retry mechanism
- Risk check node
- Human review routing

The project can run in local heuristic mode using the bundled knowledge base. If `OPENAI_API_KEY` is configured, the classifier, planner, generator, validator, and risk reviewer can use an LLM.
