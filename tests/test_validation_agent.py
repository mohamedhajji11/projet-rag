"""Tests for the validation agent's output parsing logic."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _parse_validation_output(val_text: str) -> dict:
    """Parse validation agent output, mirroring AgentValidation.validate() parsing."""
    status = "UNKNOWN"
    if "STATUS: PASS" in val_text.upper():
        status = "PASS"
    elif "STATUS: FAIL" in val_text.upper():
        status = "FAIL"

    justification = (
        val_text.split("JUSTIFICATION:")[-1].strip()
        if "JUSTIFICATION:" in val_text
        else val_text
    )

    return {"status": status, "justification": justification}


class TestValidationOutputParser:
    """Test the STATUS/JUSTIFICATION parser."""

    def test_pass_status(self):
        """Parse PASS status correctly."""
        text = "STATUS: PASS\nJUSTIFICATION: Toutes les affirmations sont supportées."
        result = _parse_validation_output(text)
        assert result["status"] == "PASS"
        assert "supportées" in result["justification"]

    def test_fail_status(self):
        """Parse FAIL status correctly."""
        text = "STATUS: FAIL\nJUSTIFICATION: L'affirmation sur le score n'est pas dans les sources."
        result = _parse_validation_output(text)
        assert result["status"] == "FAIL"
        assert "score" in result["justification"]

    def test_case_insensitive(self):
        """Status parsing should be case-insensitive."""
        text = "status: pass\njustification: Everything checks out."
        result = _parse_validation_output(text)
        assert result["status"] == "PASS"

    def test_unknown_status(self):
        """Unrecognized format should result in UNKNOWN."""
        text = "La réponse semble correcte dans l'ensemble."
        result = _parse_validation_output(text)
        assert result["status"] == "UNKNOWN"

    def test_no_justification_label(self):
        """When no JUSTIFICATION: label, full text becomes justification."""
        text = "STATUS: PASS\nLa réponse est fidèle."
        result = _parse_validation_output(text)
        assert result["status"] == "PASS"
        # Without the JUSTIFICATION: label, raw text is the justification
        assert "STATUS: PASS" in result["justification"]

    def test_multiline_justification(self):
        """Justification can span multiple lines."""
        text = """STATUS: FAIL
JUSTIFICATION: Plusieurs problèmes détectés:
1. L'affirmation sur le taux est inventée.
2. La date mentionnée n'apparaît dans aucune source."""
        result = _parse_validation_output(text)
        assert result["status"] == "FAIL"
        assert "taux" in result["justification"]
        assert "date" in result["justification"]

    def test_empty_input(self):
        """Empty input should return UNKNOWN."""
        result = _parse_validation_output("")
        assert result["status"] == "UNKNOWN"

    def test_pass_with_extra_whitespace(self):
        """Handle extra whitespace around status."""
        text = "  STATUS: PASS  \n  JUSTIFICATION:  Tout est correct.  "
        result = _parse_validation_output(text)
        assert result["status"] == "PASS"
        assert result["justification"].strip() == "Tout est correct."


class TestValidationAgentEdgeCases:
    """Test edge cases for the validation agent (without LLM calls)."""

    def test_empty_answer_fails(self):
        """Validate should fail for empty answers without calling LLM."""
        from src.agents.agent_validation import AgentValidation

        # Create agent but we won't call LLM
        # We test the early-exit logic only
        agent = AgentValidation.__new__(AgentValidation)
        agent.ollama_host = "http://localhost:11434"
        agent.llm_model = "test"
        agent.client = None
        agent.system_prompt = ""

        result = agent.validate("Question?", "", ["source text"])
        assert result["status"] == "FAIL"

    def test_error_answer_fails(self):
        """Validate should fail for error answers."""
        from src.agents.agent_validation import AgentValidation

        agent = AgentValidation.__new__(AgentValidation)
        agent.ollama_host = "http://localhost:11434"
        agent.llm_model = "test"
        agent.client = None
        agent.system_prompt = ""

        result = agent.validate("Question?", "Error: Connection refused", ["source"])
        assert result["status"] == "FAIL"

    def test_no_sources_fails(self):
        """Validate should fail when no sources provided."""
        from src.agents.agent_validation import AgentValidation

        agent = AgentValidation.__new__(AgentValidation)
        agent.ollama_host = "http://localhost:11434"
        agent.llm_model = "test"
        agent.client = None
        agent.system_prompt = ""

        result = agent.validate("Question?", "Some answer", [])
        assert result["status"] == "FAIL"
