"""FASTEXPR tokenizer, parser, and canonical printer."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TWO_CHAR = frozenset({"<=", ">=", "==", "!=", "&&", "||"})
_ONE_CHAR = frozenset("+-*/<>!?():,=;.")
_QUOTES = {'"': '"', "'": "'", "\u201c": "\u201d"}
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}
_BIN_PREC = {
    "||": 2,
    "&&": 3,
    "==": 4,
    "!=": 4,
    "<": 5,
    "<=": 5,
    ">": 5,
    ">=": 5,
    "+": 6,
    "-": 6,
    "*": 7,
    "/": 7,
}
_RIGHT_FLATTEN = {
    "+": frozenset({"+"}),
    "*": frozenset({"*"}),
    "&&": frozenset({"&&"}),
    "||": frozenset({"||"}),
}
_UNARY_PREC = 8


class ParseError(ValueError):
    def __init__(self, message: str, position: int) -> None:
        self.position = position
        super().__init__(f"{message} at position {position}")


@dataclass(frozen=True)
class Number:
    value: float
    text: str


@dataclass(frozen=True)
class String:
    value: str


@dataclass(frozen=True)
class Bool:
    value: bool


@dataclass(frozen=True)
class Ident:
    name: str


@dataclass(frozen=True)
class Unary:
    op: str
    operand: Node


@dataclass(frozen=True)
class Binary:
    op: str
    left: Node
    right: Node


@dataclass(frozen=True)
class Ternary:
    cond: Node
    then: Node
    other: Node


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple[Node, ...] = ()
    kwargs: tuple[tuple[str, Node], ...] = ()


@dataclass(frozen=True)
class Program:
    assignments: tuple[tuple[str, Node], ...]
    result: Node


Node = Number | String | Bool | Ident | Unary | Binary | Ternary | Call | Program


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    start: int
    value: Any = None


def _is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _scan_number(source: str, start: int) -> tuple[str, int]:
    n = len(source)
    i = start
    if source[i] == ".":
        i += 1
        if i >= n or not _is_digit(source[i]):
            raise ParseError("invalid number", start)
        while i < n and _is_digit(source[i]):
            i += 1
    else:
        while i < n and _is_digit(source[i]):
            i += 1
        if i < n and source[i] == ".":
            nxt = source[i + 1] if i + 1 < n else ""
            ident_start = nxt == "_" or ("A" <= nxt <= "Z") or ("a" <= nxt <= "z")
            if _is_digit(nxt):
                i += 1
                while i < n and _is_digit(source[i]):
                    i += 1
            elif nxt in {"e", "E"} or not ident_start:
                i += 1
    if i < n and source[i] in {"e", "E"}:
        i += 1
        if i < n and source[i] in {"+", "-"}:
            i += 1
        exp = i
        while i < n and _is_digit(source[i]):
            i += 1
        if i == exp:
            raise ParseError("invalid number", start)
    text = source[start:i]
    try:
        float(text)
    except ValueError as exc:
        raise ParseError("invalid number", start) from exc
    return text, i


def _scan_string(source: str, start: int) -> tuple[str, int]:
    closer = _QUOTES[source[start]]
    chars: list[str] = []
    i = start + 1
    n = len(source)
    while i < n:
        ch = source[i]
        if ch == "\\":
            if i + 1 >= n:
                raise ParseError("unterminated string", start)
            chars.append(_ESCAPES.get(source[i + 1], source[i + 1]))
            i += 2
            continue
        if ch == closer:
            return "".join(chars), i + 1
        chars.append(ch)
        i += 1
    raise ParseError("unterminated string", start)


def _tokenize_all(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        if ch in _QUOTES:
            start = i
            value, i = _scan_string(source, start)
            tokens.append(_Token("STRING", value, start, value))
            continue
        if _is_digit(ch) or (ch == "." and i + 1 < n and _is_digit(source[i + 1])):
            start = i
            text, i = _scan_number(source, start)
            tokens.append(_Token("NUMBER", text, start, float(text)))
            continue
        if ch == "_" or "A" <= ch <= "Z" or "a" <= ch <= "z":
            match = _IDENT_RE.match(source, i)
            if match is None:
                raise ParseError(f"unexpected character {ch!r}", i)
            text = match.group(0)
            i = match.end()
            if text.lower() in {"true", "false"}:
                tokens.append(_Token("BOOL", text, match.start(), text.lower() == "true"))
            else:
                tokens.append(_Token("IDENT", text, match.start(), text))
            continue
        if i + 1 < n and source[i : i + 2] in _TWO_CHAR:
            tokens.append(_Token("OP", source[i : i + 2], i, source[i : i + 2]))
            i += 2
            continue
        if ch in _ONE_CHAR:
            tokens.append(_Token("OP", ch, i, ch))
            i += 1
            continue
        raise ParseError(f"unexpected character {ch!r}", i)
    tokens.append(_Token("EOF", "", n, None))
    return tokens


class _Parser:
    def __init__(self, source: str) -> None:
        self.source = source
        self.tokens = _tokenize_all(source)
        self.pos = 0

    def _current(self) -> _Token:
        return self.tokens[self.pos]

    def _advance(self) -> _Token:
        tok = self.tokens[self.pos]
        if tok.kind != "EOF":
            self.pos += 1
        return tok

    def _check(self, kind: str) -> bool:
        return self._current().kind == kind

    def _check_op(self, text: str) -> bool:
        tok = self._current()
        return tok.kind == "OP" and tok.text == text

    def _match_op(self, text: str) -> bool:
        if self._check_op(text):
            self._advance()
            return True
        return False

    def _expect_op(self, text: str) -> _Token:
        tok = self._current()
        if tok.kind == "OP" and tok.text == text:
            return self._advance()
        if tok.kind == "EOF":
            raise ParseError(f"expected '{text}'", tok.start)
        raise ParseError(f"expected '{text}'", tok.start)

    def _lookahead_op(self, text: str) -> bool:
        nxt = self.pos + 1
        if nxt >= len(self.tokens):
            return False
        tok = self.tokens[nxt]
        return tok.kind == "OP" and tok.text == text

    def parse_program(self) -> Node:
        if self._check("EOF"):
            raise ParseError("empty expression", 0)
        items: list[tuple[str, str | None, Node, int]] = []
        while True:
            items.append(self._parse_statement())
            if not self._match_op(";"):
                break
            if self._check("EOF"):
                break
        if not self._check("EOF"):
            tok = self._current()
            raise ParseError(f"unexpected token {tok.text!r}", tok.start)
        if len(items) == 1 and items[0][0] == "expr":
            return items[0][2]
        assignments: list[tuple[str, Node]] = []
        result: Node | None = None
        for index, (kind, name, expr, pos) in enumerate(items):
            if index < len(items) - 1:
                if kind != "assign" or name is None:
                    raise ParseError("expected assignment", pos)
                assignments.append((name, expr))
            elif kind != "expr":
                raise ParseError("expected expression", pos)
            else:
                result = expr
        if result is None or not assignments:
            pos = items[-1][3]
            raise ParseError("expected expression", pos)
        return Program(tuple(assignments), result)

    def _parse_statement(self) -> tuple[str, str | None, Node, int]:
        pos = self._current().start
        if self._check("IDENT") and self._lookahead_op("="):
            name = self._advance().text
            self._expect_op("=")
            return ("assign", name, self._parse_expression(), pos)
        return ("expr", None, self._parse_expression(), pos)

    def _parse_expression(self) -> Node:
        return self._parse_ternary()

    def _parse_ternary(self) -> Node:
        cond = self._parse_or()
        if not self._match_op("?"):
            return cond
        then = self._parse_expression()
        self._expect_op(":")
        return Ternary(cond, then, self._parse_ternary())

    def _parse_or(self) -> Node:
        return self._parse_binary(self._parse_and, {"||"})

    def _parse_and(self) -> Node:
        return self._parse_binary(self._parse_equality, {"&&"})

    def _parse_equality(self) -> Node:
        return self._parse_binary(self._parse_comparison, {"==", "!="})

    def _parse_comparison(self) -> Node:
        return self._parse_binary(self._parse_addition, {"<", "<=", ">", ">="})

    def _parse_addition(self) -> Node:
        return self._parse_binary(self._parse_multiplication, {"+", "-"})

    def _parse_multiplication(self) -> Node:
        return self._parse_binary(self._parse_unary, {"*", "/"})

    def _parse_binary(self, higher: Any, ops: set[str]) -> Node:
        left = higher()
        while self._current().kind == "OP" and self._current().text in ops:
            op = self._advance().text
            left = Binary(op, left, higher())
        return left

    def _parse_unary(self) -> Node:
        if self._current().kind == "OP" and self._current().text in {"-", "+", "!"}:
            op = self._advance().text
            return Unary(op, self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> Node:
        tok = self._current()
        if tok.kind == "NUMBER":
            self._advance()
            return Number(float(tok.text), tok.text)
        if tok.kind == "STRING":
            self._advance()
            return String(str(tok.value))
        if tok.kind == "BOOL":
            self._advance()
            return Bool(bool(tok.value))
        if tok.kind == "IDENT":
            self._advance()
            if self._match_op("("):
                return self._parse_call(tok.text)
            return Ident(tok.text)
        if tok.kind == "OP" and tok.text == "(":
            self._advance()
            expr = self._parse_expression()
            self._expect_op(")")
            return expr
        if tok.kind == "EOF":
            raise ParseError("unexpected end of input", tok.start)
        raise ParseError(f"unexpected token {tok.text!r}", tok.start)

    def _parse_call(self, name: str) -> Call:
        args: list[Node] = []
        kwargs: list[tuple[str, Node]] = []
        seen_kw = False
        if not self._check_op(")"):
            while True:
                if self._check("IDENT") and self._lookahead_op("="):
                    key_tok = self._advance()
                    self._expect_op("=")
                    if any(key == key_tok.text for key, _ in kwargs):
                        raise ParseError(f"duplicate keyword '{key_tok.text}'", key_tok.start)
                    kwargs.append((key_tok.text, self._parse_expression()))
                    seen_kw = True
                else:
                    if seen_kw:
                        raise ParseError("positional argument after keyword", self._current().start)
                    args.append(self._parse_expression())
                if not self._match_op(","):
                    break
                if self._check_op(")"):
                    break
        self._expect_op(")")
        return Call(name.lower(), tuple(args), tuple(kwargs))


def parse(source: str) -> Node:
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    return _Parser(source).parse_program()


def _format_number(value: float) -> str:
    if not math.isfinite(value):
        return str(value)
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return format(value, ".15g")


def _format_string(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _node_prec(node: Node) -> int:
    if isinstance(node, Ternary):
        return 1
    if isinstance(node, Binary):
        return _BIN_PREC[node.op]
    if isinstance(node, Unary):
        return _UNARY_PREC
    return 9


def _needs_paren(parent_op: str, parent_prec: int, child: Node, side: str) -> bool:
    child_prec = _node_prec(child)
    if child_prec > parent_prec:
        return False
    if child_prec < parent_prec:
        return True
    if side == "left":
        return False
    if isinstance(child, Binary) and child.op in _RIGHT_FLATTEN.get(parent_op, frozenset()):
        return False
    return True


def to_source(node: Node) -> str:
    if isinstance(node, Number):
        return _format_number(node.value)
    if isinstance(node, String):
        return _format_string(node.value)
    if isinstance(node, Bool):
        return "true" if node.value else "false"
    if isinstance(node, Ident):
        return node.name
    if isinstance(node, Unary):
        if node.op in {"-", "+"} and isinstance(node.operand, Number):
            return f"{node.op}{_format_number(node.operand.value)}"
        inner = to_source(node.operand)
        if _node_prec(node.operand) < _UNARY_PREC:
            inner = f"({inner})"
        return f"{node.op}{inner}"
    if isinstance(node, Binary):
        prec = _BIN_PREC[node.op]
        left = to_source(node.left)
        right = to_source(node.right)
        if _needs_paren(node.op, prec, node.left, "left"):
            left = f"({left})"
        if _needs_paren(node.op, prec, node.right, "right"):
            right = f"({right})"
        return f"{left} {node.op} {right}"
    if isinstance(node, Ternary):
        cond = to_source(node.cond)
        if _node_prec(node.cond) <= 1:
            cond = f"({cond})"
        return f"{cond} ? {to_source(node.then)} : {to_source(node.other)}"
    if isinstance(node, Call):
        parts = [to_source(arg) for arg in node.args]
        parts.extend(f"{key}={to_source(value)}" for key, value in node.kwargs)
        return f"{node.name.lower()}({', '.join(parts)})"
    if isinstance(node, Program):
        chunks = [f"{name} = {to_source(expr)}" for name, expr in node.assignments]
        chunks.append(to_source(node.result))
        return "; ".join(chunks)
    raise TypeError(f"unsupported node {type(node).__name__}")


def canonical_hash(source_or_node: str | Node) -> str:
    source = source_or_node if isinstance(source_or_node, str) else to_source(source_or_node)
    text = to_source(parse(source))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def walk(node: Node) -> Iterator[Node]:
    yield node
    if isinstance(node, Unary):
        yield from walk(node.operand)
    elif isinstance(node, Binary):
        yield from walk(node.left)
        yield from walk(node.right)
    elif isinstance(node, Ternary):
        yield from walk(node.cond)
        yield from walk(node.then)
        yield from walk(node.other)
    elif isinstance(node, Call):
        for arg in node.args:
            yield from walk(arg)
        for _, value in node.kwargs:
            yield from walk(value)
    elif isinstance(node, Program):
        for _, expr in node.assignments:
            yield from walk(expr)
        yield from walk(node.result)


def call_names(node: Node) -> list[str]:
    return [item.name.lower() for item in walk(node) if isinstance(item, Call)]


def operators_used(node: Node) -> list[str]:
    return sorted(set(call_names(node)))


def operator_count(node: Node) -> int:
    count = 0
    for item in walk(node):
        if isinstance(item, (Call, Binary, Ternary)):
            count += 1
        elif isinstance(item, Unary) and not (
            item.op in {"-", "+"} and isinstance(item.operand, Number)
        ):
            count += 1
    return count


def depth(node: Node) -> int:
    if isinstance(node, (Call, Binary, Ternary, Unary)):
        children = _child_nodes(node)
        return 1 + max((depth(child) for child in children), default=0)
    if isinstance(node, Program):
        children = [expr for _, expr in node.assignments]
        children.append(node.result)
        return max((depth(child) for child in children), default=0)
    return 0


def _child_nodes(node: Node) -> list[Node]:
    if isinstance(node, Unary):
        return [node.operand]
    if isinstance(node, Binary):
        return [node.left, node.right]
    if isinstance(node, Ternary):
        return [node.cond, node.then, node.other]
    if isinstance(node, Call):
        return [*node.args, *[value for _, value in node.kwargs]]
    return []


def identifiers(node: Node) -> set[str]:
    assigned = {name for name, _ in node.assignments} if isinstance(node, Program) else set()
    return {
        item.name
        for item in walk(node)
        if isinstance(item, Ident) and item.name not in assigned
    }


def _is_node(value: Any) -> bool:
    return isinstance(value, (Number, String, Bool, Ident, Unary, Binary, Ternary, Call, Program))


def substitute(node_or_source: Node | str, mapping: Mapping[str, Node | str]) -> Node:
    node = parse(node_or_source) if isinstance(node_or_source, str) else node_or_source
    resolved: dict[str, Node] = {}
    for key, value in mapping.items():
        if isinstance(value, str):
            resolved[key] = parse(value)
        elif _is_node(value):
            resolved[key] = value
        else:
            raise TypeError(f"cannot substitute {key!r} with {type(value).__name__}")
    return _substitute(node, resolved)


def _substitute(node: Node, mapping: Mapping[str, Node]) -> Node:
    if isinstance(node, Ident):
        return mapping.get(node.name, node)
    if isinstance(node, Unary):
        return Unary(node.op, _substitute(node.operand, mapping))
    if isinstance(node, Binary):
        return Binary(node.op, _substitute(node.left, mapping), _substitute(node.right, mapping))
    if isinstance(node, Ternary):
        return Ternary(
            _substitute(node.cond, mapping),
            _substitute(node.then, mapping),
            _substitute(node.other, mapping),
        )
    if isinstance(node, Call):
        args = tuple(_substitute(arg, mapping) for arg in node.args)
        kwargs = tuple((key, _substitute(value, mapping)) for key, value in node.kwargs)
        return Call(node.name, args, kwargs)
    if isinstance(node, Program):
        assignments = tuple((name, _substitute(expr, mapping)) for name, expr in node.assignments)
        return Program(assignments, _substitute(node.result, mapping))
    return node


def negate(source: str) -> str:
    node = parse(source)
    if isinstance(node, Program):
        result = node.result.operand if isinstance(node.result, Unary) and node.result.op == "-" else Unary("-", node.result)
        return to_source(Program(node.assignments, result))
    if isinstance(node, Unary) and node.op == "-":
        return to_source(node.operand)
    return to_source(Unary("-", node))


__all__ = [
    "Binary",
    "Bool",
    "Call",
    "Ident",
    "Node",
    "Number",
    "ParseError",
    "Program",
    "String",
    "Ternary",
    "Unary",
    "call_names",
    "canonical_hash",
    "depth",
    "identifiers",
    "negate",
    "operator_count",
    "operators_used",
    "parse",
    "substitute",
    "to_source",
    "walk",
]
