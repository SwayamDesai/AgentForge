"""Structured reviewer decisions must fail closed."""

from unittest.mock import MagicMock

from src.agents.review import ReviewAgent


def test_incomplete_review_json_is_not_approved() -> None:
    agent = ReviewAgent(MagicMock(), MagicMock(), MagicMock())
    result = agent._parse_output("{}")
    assert result["approved"] is False
    assert result["comments"][0]["severity"] == "BLOCKER"
