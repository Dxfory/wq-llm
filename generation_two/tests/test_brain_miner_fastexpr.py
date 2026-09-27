"""FASTEXPR parser, printer, and tree helpers."""

from __future__ import annotations

import hashlib

import pytest

from generation_two.brain_miner.fastexpr import (
    Binary,
    Bool,
    Call,
    Ident,
    Number,
    ParseError,
    Program,
    String,
    Ternary,
    Unary,
    call_names,
    canonical_hash,
    depth,
    identifiers,
    negate,
    operator_count,
    operators_used,
    parse,
    substitute,
    to_source,
    walk,
)


def _stable(source: str) -> str:
    once = to_source(parse(source))
    assert to_source(parse(once)) == once
    return once


def test_canonical_hash_ignores_spacing_and_accepts_nodes():
    left = canonical_hash("a+b")
    right = canonical_hash(" a + b ")
    assert left == right
    assert left == canonical_hash(parse("a+b"))
    assert left == hashlib.sha1(b"a + b").hexdigest()
    assert len(left) == 40


def test_precedence_unary_mul_add_and_subtraction_associativity():
    node = parse("-a * b + c")
    assert isinstance(node, Binary) and node.op == "+"
    assert isinstance(node.left, Binary) and node.left.op == "*"
    assert isinstance(node.left.left, Unary) and node.left.left.op == "-"
    assert _stable("-a * b + c") == "-a * b + c"

    flat = parse("a - b - c")
    assert isinstance(flat.left, Binary) and flat.left.op == "-"
    assert _stable("a - b - c") == "a - b - c"
    grouped = parse("a - (b - c)")
    assert isinstance(grouped.right, Binary) and grouped.right.op == "-"
    assert _stable("a - (b - c)") == "a - (b - c)"
    assert _stable("a / b / c") == "a / b / c"
    assert _stable("a / (b / c)") == "a / (b / c)"
    assert _stable("(a + b) * c") == "(a + b) * c"
    assert _stable("a + b * c") == "a + b * c"


def test_comparison_logical_and_ternary_precedence():
    compared = parse("a == b < c")
    assert compared.op == "==" and isinstance(compared.right, Binary) and compared.right.op == "<"
    assert _stable("a == b < c") == "a == b < c"
    wrapped = parse("(a == b) < c")
    assert wrapped.op == "<" and isinstance(wrapped.left, Binary)
    assert _stable("(a == b) < c") == "(a == b) < c"
    assert _stable("a < b + c") == "a < b + c"
    assert _stable("(a < b) + c") == "(a < b) + c"
    assert _stable("a || b && c") == "a || b && c"
    assert _stable("(a || b) && c") == "(a || b) && c"
    assert _stable("!a && b") == "!a && b"

    ternary = parse("a ? b : c ? d : e")
    assert isinstance(ternary, Ternary) and isinstance(ternary.other, Ternary)
    assert not isinstance(ternary.then, Ternary)
    assert _stable("a ? b : c ? d : e") == "a ? b : c ? d : e"
    cond = parse("(a ? b : c) ? d : e")
    assert isinstance(cond.cond, Ternary)
    assert _stable("(a ? b : c) ? d : e") == "(a ? b : c) ? d : e"


def test_calls_kwargs_and_string_normalization():
    src = 'bucket(rank(cap), range="0.1,1,0.1")'
    node = parse(src)
    assert isinstance(node, Call)
    assert node.kwargs[0][0] == "range"
    assert isinstance(node.kwargs[0][1], String)
    assert _stable(src) == src
    curly = "bucket(rank(cap), range=\u201c0.1,1,0.1\u201d)"
    quoted = "bucket(rank(cap), range='0.1,1,0.1')"
    assert _stable(curly) == src
    assert _stable(quoted) == src
    assert _stable("Rank(Close)") == "rank(Close)"
    assert _stable("f(a, b, key=c)") == "f(a, b, key=c)"


def test_numbers_bools_and_negative_literals():
    assert _stable("120.0") == "120"
    assert _stable(".5") == "0.5"
    assert _stable("1e-3") == "0.001"
    assert _stable("1e-5") == "1e-05"
    assert _stable("-5") == "-5"
    assert _stable("-120.0") == "-120"
    assert _stable("+5") == "+5"
    number = parse("-5")
    assert isinstance(number, Unary) and isinstance(number.operand, Number)
    assert number.operand.value == 5
    assert parse("TRUE") == Bool(True)
    assert parse("False") == Bool(False)
    assert _stable("TRUE") == "true"
    assert canonical_hash("0.10*x") == canonical_hash("0.1 * x")


def test_programs_trailing_semicolon_and_bare_expressions():
    src = "a = ts_mean(close, 5); b = ts_mean(close, 20); rank(a - b)"
    node = parse(src)
    assert isinstance(node, Program)
    assert [name for name, _ in node.assignments] == ["a", "b"]
    assert _stable(src) == src
    assert _stable(src + ";") == src
    assert isinstance(parse("ts_mean(close, 5);"), Call)
    assert isinstance(parse("a = 1; b"), Program)
    assert _stable("  a=1;  b  ; ") == "a = 1; b"


def test_negate_substitute_and_tree_metrics():
    assert negate("rank(x)") == "-rank(x)"
    assert negate("-rank(x)") == "rank(x)"
    assert negate("a + b") == "-(a + b)"
    assert negate("-(a + b)") == "a + b"
    program = "a = ts_mean(close, 5); rank(a)"
    assert negate(program) == "a = ts_mean(close, 5); -rank(a)"
    assert negate(negate(program)) == program

    replaced = substitute("ts_mean(x, 20)", {"x": "close"})
    assert to_source(replaced) == "ts_mean(close, 20)"
    replaced = substitute(parse("a + b"), {"a": Ident("close"), "b": "open"})
    assert to_source(replaced) == "close + open"
    replaced = substitute("f(x, key=y)", {"y": "z"})
    assert to_source(replaced) == "f(x, key=z)"

    expr = parse("-a * b + c")
    assert operator_count(expr) == 3
    assert depth(expr) == 3
    assert identifiers(expr) == {"a", "b", "c"}
    assert operator_count(parse("-5")) == 0
    assert depth(parse("-5")) == 1
    assert operator_count(parse("--5")) == 1
    assert depth(parse("close")) == 0
    assert operator_count(parse("a + b")) == 1

    prog = parse("a = ts_mean(close, 5); b = ts_mean(close, 20); rank(a - b)")
    assert identifiers(prog) == {"close"}
    assert operator_count(prog) == 4
    assert depth(prog) == 2
    assert call_names(prog) == ["ts_mean", "ts_mean", "rank"]
    assert operators_used(prog) == ["rank", "ts_mean"]
    assert call_names(parse("rank(rank(close))")) == ["rank", "rank"]


def test_walk_is_preorder_and_includes_kwargs_and_assignments():
    added = parse("a + b * c")
    assert [type(item) for item in walk(added)] == [Binary, Ident, Binary, Ident, Ident]
    node = parse("a = f(x, k=y); a")
    idents = [item.name for item in walk(node) if isinstance(item, Ident)]
    assert idents == ["x", "y", "a"]
    assert isinstance(next(walk(node)), Program)
    bucket = parse('bucket(rank(cap), range="0.1,1,0.1")')
    assert identifiers(bucket) == {"cap"}
    assert any(isinstance(item, String) for item in walk(bucket))


def test_parse_errors_include_position():
    with pytest.raises(ParseError, match=r"position \d+") as unbalanced:
        parse("(a + b")
    assert isinstance(unbalanced.value, ValueError)
    assert isinstance(unbalanced.value.position, int)

    with pytest.raises(ParseError, match=r"positional argument after keyword at position \d+"):
        parse("f(a, k=1, b)")

    with pytest.raises(ParseError, match=r"position \d+"):
        parse("a = 1")
    with pytest.raises(ParseError, match=r"position \d+"):
        parse("1; 2")
    with pytest.raises(ParseError, match=r"position \d+"):
        parse("")


@pytest.mark.parametrize(
    "source",
    [
        "a+b",
        " -a * b + c ",
        "a - (b - c)",
        "a < b + c == d",
        "a && b || c ? d : e",
        "(a ? b : c) ? d : e",
        'bucket(rank(cap), range="0.1,1,0.1")',
        "a = ts_mean(close, 5); b = ts_mean(close, 20); rank(a - b)",
        "trade_when(volume > adv20, rank(-ts_mean(returns, 5)), -1)",
        "1e-3 * .5 + 120.0",
    ],
)
def test_printer_round_trip(source: str):
    assert _stable(source) == to_source(parse(source))
