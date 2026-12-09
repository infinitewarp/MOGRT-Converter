"""Tests for the AE-to-JS expression transpiler."""

import pytest

from mogrt_converter.transpile import transpile


def test_basic_array_add():
    result = transpile("[1,2]+[3,4]")
    assert "__bin" in result


def test_simple_passthrough():
    result = transpile("value")
    assert result == "value"


def test_regex_with_unusual_escape():
    """Expressions using regex patterns that esprima parses with range=None must not crash.

    Tolerant esprima parsing can produce AST nodes with range=None for some
    patterns (e.g. regex with octal-like escapes). The transpiler must skip
    such nodes rather than raising TypeError when sorting children by range.
    """
    # Mimics a word-split typewriter expression that uses a regex with \3
    src = r'var w = src.split(/[\3\s]/); w.length'
    # Must not raise
    result = transpile(src)
    assert isinstance(result, str)
    assert "w.length" in result


def test_no_crash_on_complex_expression():
    """A multi-branch expression with arithmetic transpiles without crashing."""
    src = """
var x = 100;
var y = x * 2;
if (y > 50) {
    y - 10;
} else {
    value;
}
"""
    result = transpile(src)
    assert "__bin" in result
