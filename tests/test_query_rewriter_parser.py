"""Tests for V5 query rewriter parsing logic."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _parse_reformulations(raw_text: str):
    """Standalone parser mirroring QueryRewriter._parse_reformulations."""
    import re

    lines = raw_text.strip().split("\n")
    reformulations = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        cleaned = re.sub(r"^[\d]+[.\)]\s*", "", line)
        cleaned = re.sub(r"^[-•*]\s*", "", cleaned)
        cleaned = cleaned.strip()

        if cleaned and len(cleaned) > 5:
            reformulations.append(cleaned)

    return reformulations


class TestQueryRewriterParser:
    """Test the LLM output parser for query reformulations."""

    def test_numbered_list(self):
        """Parse numbered reformulations (1. ..., 2. ..., 3. ...)."""
        raw = """1. Qu'est-ce que la génération augmentée par récupération ?
2. Comment fonctionne le RAG dans les systèmes d'IA ?
3. Expliquez le concept de RAG en intelligence artificielle."""

        result = _parse_reformulations(raw)
        assert len(result) == 3
        assert "Qu'est-ce que la génération augmentée" in result[0]

    def test_parenthesis_numbered_list(self):
        """Parse 1) ... style numbering."""
        raw = """1) Le RAG, comment ça marche ?
2) Quel est le fonctionnement du RAG ?
3) Décrivez le pipeline RAG."""

        result = _parse_reformulations(raw)
        assert len(result) == 3

    def test_bullet_list(self):
        """Parse bullet-pointed reformulations."""
        raw = """- Comment fonctionne le RAG ?
- Qu'est-ce que la génération augmentée ?
- Expliquez le RAG en détail."""

        result = _parse_reformulations(raw)
        assert len(result) == 3

    def test_plain_lines(self):
        """Parse plain lines without numbering."""
        raw = """Comment fonctionne le RAG ?
Qu'est-ce que la génération augmentée par récupération ?
Expliquez le concept de RAG."""

        result = _parse_reformulations(raw)
        assert len(result) == 3

    def test_empty_input(self):
        """Empty input should return empty list."""
        assert _parse_reformulations("") == []
        assert _parse_reformulations("   ") == []

    def test_short_lines_filtered(self):
        """Lines shorter than 5 chars should be filtered out."""
        raw = """1. Comment fonctionne le RAG ?
2. oui
3. Expliquez le RAG en détail."""

        result = _parse_reformulations(raw)
        assert len(result) == 2  # "oui" is too short

    def test_empty_lines_skipped(self):
        """Empty lines between reformulations should be skipped."""
        raw = """1. Comment fonctionne le RAG ?

2. Qu'est-ce que le RAG ?

3. Expliquez le pipeline RAG."""

        result = _parse_reformulations(raw)
        assert len(result) == 3

    def test_mixed_formatting(self):
        """Handle mixed numbering and bullet styles."""
        raw = """1. Première reformulation ici
- Deuxième reformulation avec tiret
3) Troisième avec parenthèse"""

        result = _parse_reformulations(raw)
        assert len(result) == 3

    def test_unicode_bullets(self):
        """Handle unicode bullet characters (•)."""
        raw = """• Comment fonctionne le RAG ?
• Qu'est-ce que le RAG exactement ?
• Expliquez le concept de RAG."""

        result = _parse_reformulations(raw)
        assert len(result) == 3

    def test_asterisk_bullets(self):
        """Handle asterisk bullets (*)."""
        raw = """* Reformulation numéro un
* Reformulation numéro deux
* Reformulation numéro trois"""

        result = _parse_reformulations(raw)
        assert len(result) == 3
