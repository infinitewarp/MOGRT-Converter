"""Tests for expression evaluation on text properties that have Essential Graphics overrides.

An Essential Graphics text control sets an override on the Source Text property so that
the user's chosen text is used instead of the template default. Previously this override
also suppressed expression evaluation, so animated text effects (e.g. a typewriter
animation that progressively reveals words) would not run.

The fix allows expressions to still run on text overrides: the override supplies the
content and the expression supplies the animation.  Non-text overrides (position, colour,
etc.) continue to bypass expressions as before.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from mogrt_converter.evaluator import Evaluator, TextValue


# ---------------------------------------------------------------------------
# Minimal helpers
# ---------------------------------------------------------------------------

def _prop(*, value="hello", expression="", expression_enabled=False, keyframes=False):
    """Return a mock property object."""
    p = MagicMock()
    p.value = value
    p.keyframes = [MagicMock()] if keyframes else []
    p.value_at_time.return_value = value
    p.expression = expression
    p.expression_enabled = expression_enabled
    p.match_name = "ADBE Text Document"
    p.name = "Source Text"
    p.parent_property = None
    return p


def _evaluator():
    """Return a bare Evaluator with a fake mogrt."""
    mogrt = MagicMock()
    mogrt.project.compositions = []
    mogrt.controls = []
    with patch("mogrt_converter.evaluator.Evaluator.__init__", lambda self, m, v=None: None):
        ev = Evaluator.__new__(Evaluator)
    ev.mogrt = mogrt
    ev.overrides = {}
    ev._cache = {}
    ev._failed = set()
    ev._stack = []
    ev.errors = {}
    return ev


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTextOverrideExpression:

    def test_no_override_expression_runs(self):
        """Without any override, expressions evaluate normally."""
        ev = _evaluator()
        p = _prop(value=TextValue("original", MagicMock()),
                  expression="'modified'",
                  expression_enabled=True)

        # patch _run_expression to return a known TextValue
        modified = TextValue("modified", MagicMock())
        with patch.object(ev, "_run_expression", return_value=modified) as mock_run:
            result = ev.value(p, 0.0)
        mock_run.assert_called_once()
        assert result is modified

    def test_text_override_expression_still_runs(self):
        """A text override must not suppress expression evaluation."""
        ev = _evaluator()
        p = _prop(value=TextValue("template default", MagicMock()),
                  expression="'animated'",
                  expression_enabled=True)
        # Simulate the Essential Graphics override for a text control
        ev.overrides[id(p)] = ("text", "user title")

        animated = TextValue("animated", MagicMock())
        with patch.object(ev, "_run_expression", return_value=animated) as mock_run:
            result = ev.value(p, 1.0)
        mock_run.assert_called_once(), "expression must run even with a text override"
        assert result is animated

    def test_non_text_override_suppresses_expression(self):
        """Non-text overrides (e.g. position/colour) must still bypass expressions."""
        ev = _evaluator()
        p = _prop(value=100.0, expression="value * 2", expression_enabled=True)
        # Simulate a numeric (non-text) override
        ev.overrides[id(p)] = ("point", [0.5, 0.5])

        with patch.object(ev, "_run_expression") as mock_run:
            ev.value(p, 0.0)
        mock_run.assert_not_called(), "non-text override must suppress expression"

    def test_text_override_raw_value_used_as_base(self):
        """The override string is the base value passed into the expression."""
        ev = _evaluator()
        base_doc = MagicMock()
        p = _prop(value=TextValue("template", base_doc), expression_enabled=False)
        ev.overrides[id(p)] = ("text", "user title")

        result = ev.value(p, 0.0)
        assert isinstance(result, TextValue)
        assert result.text == "user title"
