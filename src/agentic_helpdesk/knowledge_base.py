from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


def load_knowledge_base(path: Path) -> dict[str, list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _score(query: str, text: str, keywords: list[str] | None = None) -> float:
    query_tokens = _tokenize(query)
    text_tokens = _tokenize(text)
    overlap = len(query_tokens & text_tokens)
    ratio = SequenceMatcher(None, query.lower(), text.lower()).ratio()
    keyword_hits = 0
    if keywords:
        keyword_hits = len(query_tokens & {keyword.lower() for keyword in keywords})
    return overlap * 0.25 + keyword_hits * 0.5 + ratio


def _format_match(section: str, record: dict[str, Any], score: float) -> dict[str, Any]:
    return {
        "section": section,
        "id": record.get("id", ""),
        "title": record.get("title", ""),
        "source": record.get("source", section.title()),
        "score": round(score, 3),
        "content": record,
    }


def search_records(query: str, records: list[dict[str, Any]], section: str, limit: int = 3) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for record in records:
        haystack = " ".join(str(value) for key, value in record.items() if key != "keywords")
        score = _score(query, haystack, record.get("keywords", []))
        if score > 0.2:
            ranked.append(_format_match(section, record, score))
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:limit]


def retrieve_support_context(query: str, knowledge_base: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    matches.extend(search_records(query, knowledge_base.get("faqs", []), "faq"))
    matches.extend(search_records(query, knowledge_base.get("policies", []), "policy"))
    matches.extend(search_records(query, knowledge_base.get("tickets", []), "ticket"))
    matches.sort(key=lambda item: item["score"], reverse=True)
    return matches[:5]


def format_support_context(matches: list[dict[str, Any]]) -> str:
    if not matches:
        return "No matching support record was found."

    lines: list[str] = []
    for match in matches:
        content = match["content"]
        section = match["section"]
        if section == "faq":
            lines.append(
                f"FAQ: {content['title']} | Answer: {content['answer']} | Steps: {'; '.join(content['steps'])}"
            )
        elif section == "policy":
            lines.append(f"Policy: {content['title']} | Summary: {content['summary']}")
        elif section == "ticket":
            lines.append(
                f"Ticket: {content['id']} - {content['title']} | Status: {content['status']} | Summary: {content['summary']}"
            )
    return "\n".join(lines)


def summarize_matches(matches: list[dict[str, Any]]) -> str:
    if not matches:
        return "No reliable evidence was retrieved."
    top = matches[0]
    content = top["content"]
    if top["section"] == "faq":
        return content["answer"]
    if top["section"] == "policy":
        return content["summary"]
    if top["section"] == "ticket":
        return f"Ticket {content['id']} is {content['status']} and owned by {content['owner']}."
    return "Evidence retrieved."
