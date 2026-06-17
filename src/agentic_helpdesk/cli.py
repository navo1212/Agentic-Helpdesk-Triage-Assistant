from __future__ import annotations

import argparse
import json
from textwrap import indent

from .graph import run_helpdesk_workflow


DEMO_REQUESTS = [
    "How do I reset my email password?",
    "My payroll for this month is missing.",
    "I cannot access VPN after changing my laptop.",
    "The system crashed when I clicked the payment button."
]


def _print_result(result: dict) -> None:
    print("Final response:")
    print(indent(result.get("final_response", ""), "  "))
    print()
    print("Trace:")
    print(indent(" -> ".join(result.get("trace", [])), "  "))
    print()
    print("Summary:")
    summary = {
        "task_type": result.get("task_type"),
        "confidence": result.get("task_confidence"),
        "risk_level": result.get("risk_level"),
        "validation_passed": result.get("validation_passed"),
        "human_review_required": result.get("human_review_required"),
        "tool_name": result.get("tool_name"),
    }
    print(indent(json.dumps(summary, indent=2), "  "))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Agentic Helpdesk Triage Assistant.")
    parser.add_argument("request", nargs="?", help="User request to process")
    parser.add_argument("--demo", action="store_true", help="Run bundled demonstration requests")
    args = parser.parse_args()

    if args.demo:
        for index, request in enumerate(DEMO_REQUESTS, start=1):
            print(f"\n=== Demo {index}: {request} ===")
            _print_result(run_helpdesk_workflow(request))
        return

    if not args.request:
        parser.error("Provide a request string or use --demo.")

    _print_result(run_helpdesk_workflow(args.request))


if __name__ == "__main__":
    main()
