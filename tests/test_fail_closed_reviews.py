"""Structured reviewer decisions must fail closed."""

from unittest.mock import MagicMock

from src.agents.review import ReviewAgent
from src.agents.security import SecurityAgent


def test_incomplete_review_json_is_not_approved() -> None:
    agent = ReviewAgent(MagicMock(), MagicMock(), MagicMock())
    result = agent._parse_output("{}")
    assert result["approved"] is False
    assert result["comments"][0]["severity"] == "BLOCKER"


def test_incomplete_security_json_does_not_pass() -> None:
    agent = SecurityAgent(MagicMock(), MagicMock(), MagicMock())
    result = agent._parse_output("{}")
    assert result["passed"] is False
    assert result["findings"][0]["severity"] == "BLOCKER"
