import unittest
from pathlib import Path

from agentic_helpdesk.knowledge_base import format_support_context, load_knowledge_base, retrieve_support_context


class KnowledgeBaseTests(unittest.TestCase):
    def test_retrieves_relevant_faq(self) -> None:
        kb = load_knowledge_base(Path("data/knowledge_base.json"))
        matches = retrieve_support_context("reset email password", kb)
        self.assertTrue(matches)
        self.assertEqual(matches[0]["section"], "faq")

    def test_context_formatter_returns_text(self) -> None:
        kb = load_knowledge_base(Path("data/knowledge_base.json"))
        matches = retrieve_support_context("payroll missing", kb)
        text = format_support_context(matches)
        self.assertIsInstance(text, str)
        self.assertTrue(text)


if __name__ == "__main__":
    unittest.main()
