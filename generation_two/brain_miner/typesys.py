"""Typed validation of FASTEXPR against the live BRAIN operator catalog."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .fastexpr import (
    Binary,
    Bool,
    Call,
    Ident,
    Node,
    Number,
    ParseError,
    Program,
    String,
    Ternary,
    Unary,
    depth,
    identifiers,
    operator_count,
    operators_used,
    parse,
    to_source,
)

MATRIX = "MATRIX"
VECTOR = "VECTOR"
GROUP = "GROUP"
NUMBER = "NUMBER"
STRING = "STRING"
BOOL = "BOOL"
SYMBOL = "SYMBOL"
UNKNOWN = "UNKNOWN"

DEFAULT_FIELD_TYPES: dict[str, str] = {
    "open": MATRIX,
    "high": MATRIX,
    "low": MATRIX,
    "close": MATRIX,
    "vwap": MATRIX,
    "volume": MATRIX,
    "returns": MATRIX,
    "cap": MATRIX,
    "adv20": MATRIX,
    "sharesout": MATRIX,
    "dividend": MATRIX,
    "split": MATRIX,
    "adjfactor": MATRIX,
    "market": GROUP,
    "sector": GROUP,
    "industry": GROUP,
    "subindustry": GROUP,
    "exchange": GROUP,
    "country": GROUP,
    "currency": GROUP,
}

SYMBOL_FIELDS = frozenset({"ticker", "cusip", "isin", "sedol"})

_TYPE_NAMES = frozenset({MATRIX, VECTOR, GROUP, NUMBER, STRING, BOOL, SYMBOL, UNKNOWN})
_ACCEPTED: dict[str, frozenset[str]] = {
    "matrix": frozenset({MATRIX}),
    "vector": frozenset({VECTOR}),
    "group": frozenset({GROUP}),
    "group_or_matrix": frozenset({GROUP, MATRIX}),
    "number": frozenset({NUMBER}),
    "string": frozenset({STRING}),
    "bool": frozenset({BOOL}),
    "matrix_or_number": frozenset({MATRIX, NUMBER}),
}


@dataclass(frozen=True)
class Param:
    name: str
    kind: str
    optional: bool = False


@dataclass(frozen=True)
class Signature:
    params: tuple[Param, ...] = ()
    keywords: Mapping[str, str] = field(default_factory=dict)
    variadic_kind: str | None = None
    min_args: int | None = None
    returns: str | Callable[[Sequence[str]], str] = MATRIX
    one_of_keywords: tuple[str, ...] | None = None
    required_keywords: tuple[str, ...] = ()


def _blend(arg_types: Sequence[str]) -> str:
    if not arg_types:
        return UNKNOWN
    if any(kind == UNKNOWN for kind in arg_types):
        return MATRIX if any(kind == MATRIX for kind in arg_types) else UNKNOWN
    if any(kind not in {MATRIX, NUMBER} for kind in arg_types):
        return UNKNOWN
    if all(kind == NUMBER for kind in arg_types):
        return NUMBER
    return MATRIX


def _densify_returns(arg_types: Sequence[str]) -> str:
    if not arg_types or arg_types[0] == UNKNOWN:
        return UNKNOWN
    if arg_types[0] == GROUP:
        return GROUP
    return MATRIX


def _unary(kind: str, returns: str | Callable[[Sequence[str]], str] = MATRIX) -> Signature:
    return Signature(params=(Param("x", kind),), returns=returns)


def _ts_pair(keywords: dict[str, str] | None = None) -> Signature:
    return Signature(
        params=(Param("x", "matrix"), Param("d", "lookback")),
        keywords=dict(keywords or {}),
        returns=MATRIX,
    )


def _variadic(min_args: int, keywords: dict[str, str] | None = None) -> Signature:
    return Signature(
        keywords=dict(keywords or {}),
        variadic_kind="matrix_or_number",
        min_args=min_args,
        returns=_blend,
    )


def _binop(kind: str = "matrix_or_number") -> Signature:
    return Signature(
        params=(Param("x", kind), Param("y", kind)),
        returns=_blend,
    )


def _build_signatures() -> dict[str, Signature]:
    signatures: dict[str, Signature] = {}
    for name in ("abs", "log", "sqrt", "sign", "inverse", "reverse"):
        signatures[name] = _unary("matrix")
    signatures["densify"] = _unary("group_or_matrix", _densify_returns)
    signatures["to_nan"] = Signature(
        params=(Param("x", "matrix"),),
        keywords={"value": "number", "reverse": "bool"},
        returns=MATRIX,
    )
    signatures["add"] = _variadic(2, {"filter": "bool"})
    signatures["multiply"] = _variadic(2, {"filter": "bool"})
    signatures["max"] = _variadic(2)
    signatures["min"] = _variadic(2)
    signatures["subtract"] = Signature(
        params=(Param("x", "matrix_or_number"), Param("y", "matrix_or_number")),
        keywords={"filter": "bool"},
        returns=_blend,
    )
    signatures["divide"] = _binop()
    for name in ("power", "signed_power"):
        signatures[name] = Signature(
            params=(Param("x", "matrix"), Param("y", "matrix_or_number")),
            returns=MATRIX,
        )
    signatures["rank"] = Signature(
        params=(Param("x", "matrix"),),
        keywords={"rate": "number"},
        returns=MATRIX,
    )
    signatures["zscore"] = _unary("matrix")
    signatures["normalize"] = Signature(
        params=(Param("x", "matrix"),),
        keywords={"useStd": "bool", "limit": "number"},
        returns=MATRIX,
    )
    signatures["quantile"] = Signature(
        params=(Param("x", "matrix"),),
        keywords={"driver": "string", "sigma": "number"},
        returns=MATRIX,
    )
    signatures["scale"] = Signature(
        params=(Param("x", "matrix"),),
        keywords={"scale": "number", "longscale": "number", "shortscale": "number"},
        returns=MATRIX,
    )
    signatures["scale_down"] = Signature(
        params=(Param("x", "matrix"),),
        keywords={"constant": "number"},
        returns=MATRIX,
    )
    signatures["winsorize"] = Signature(
        params=(Param("x", "matrix"),),
        keywords={"std": "number"},
        returns=MATRIX,
    )
    signatures["vector_neut"] = Signature(
        params=(Param("x", "matrix"), Param("y", "matrix_or_number")),
        returns=MATRIX,
    )
    for name in (
        "ts_arg_max",
        "ts_arg_min",
        "ts_av_diff",
        "ts_count_nans",
        "ts_delay",
        "ts_delta",
        "ts_max",
        "ts_mean",
        "ts_min",
        "ts_product",
        "ts_std_dev",
        "ts_sum",
        "ts_zscore",
        "last_diff_value",
    ):
        signatures[name] = _ts_pair()
    signatures["ts_rank"] = _ts_pair({"constant": "number"})
    signatures["ts_scale"] = _ts_pair({"constant": "number"})
    signatures["ts_quantile"] = _ts_pair({"driver": "string"})
    signatures["ts_decay_linear"] = _ts_pair({"dense": "bool"})
    signatures["ts_backfill"] = Signature(
        params=(Param("x", "matrix"), Param("lookback", "lookback")),
        keywords={"lookback": "lookback", "k": "int"},
        returns=MATRIX,
    )
    signatures["kth_element"] = Signature(
        params=(Param("x", "matrix"), Param("d", "lookback"), Param("k", "int")),
        keywords={"k": "int", "ignore": "string"},
        returns=MATRIX,
    )
    signatures["jump_decay"] = Signature(
        params=(Param("x", "matrix"), Param("d", "lookback")),
        keywords={"sensitivity": "number", "force": "number"},
        returns=MATRIX,
        required_keywords=("force",),
    )
    signatures["hump"] = Signature(
        params=(Param("x", "matrix"),),
        keywords={"hump": "number"},
        returns=MATRIX,
    )
    signatures["days_from_last_change"] = _unary("matrix")
    signatures["ts_step"] = Signature(params=(Param("n", "int"),), returns=MATRIX)
    for name in ("ts_corr", "ts_covariance"):
        signatures[name] = Signature(
            params=(Param("x", "matrix"), Param("y", "matrix"), Param("d", "lookback")),
            returns=MATRIX,
        )
    signatures["ts_regression"] = Signature(
        params=(Param("y", "matrix"), Param("x", "matrix"), Param("d", "lookback")),
        keywords={"lag": "int", "rettype": "int"},
        returns=MATRIX,
    )
    signatures["ts_target_tvr_decay"] = Signature(
        params=(Param("x", "matrix"),),
        keywords={"lambda_min": "number", "lambda_max": "number", "target_tvr": "number"},
        returns=MATRIX,
    )
    signatures["ts_target_tvr_delta_limit"] = Signature(
        params=(Param("x", "matrix"), Param("y", "matrix_or_number")),
        keywords={"lambda_min": "number", "lambda_max": "number", "target_tvr": "number"},
        returns=MATRIX,
    )
    for name in ("and", "or", "equal", "greater", "greater_equal", "less", "less_equal", "not_equal"):
        signatures[name] = _binop()
    signatures["not"] = _unary("matrix_or_number", _blend)
    signatures["is_nan"] = _unary("matrix")
    signatures["if_else"] = Signature(
        params=(
            Param("condition", "matrix_or_number"),
            Param("then", "matrix_or_number"),
            Param("other", "matrix_or_number"),
        ),
        returns=_blend,
    )
    for name in (
        "group_rank",
        "group_zscore",
        "group_neutralize",
        "group_scale",
        "group_max",
        "group_min",
    ):
        signatures[name] = Signature(
            params=(Param("x", "matrix"), Param("group", "group")),
            returns=MATRIX,
        )
    signatures["group_mean"] = Signature(
        params=(Param("x", "matrix"), Param("weight", "matrix_or_number"), Param("group", "group")),
        returns=MATRIX,
    )
    signatures["group_backfill"] = Signature(
        params=(Param("x", "matrix"), Param("group", "group"), Param("d", "lookback")),
        keywords={"std": "number"},
        returns=MATRIX,
    )
    signatures["group_cartesian_product"] = Signature(
        params=(Param("g1", "group"), Param("g2", "group")),
        returns=GROUP,
    )
    signatures["bucket"] = Signature(
        params=(Param("x", "matrix"),),
        keywords={"range": "string", "buckets": "string", "skipBoth": "bool", "NaNGroup": "bool"},
        one_of_keywords=("range", "buckets"),
        returns=GROUP,
    )
    signatures["trade_when"] = Signature(
        params=(
            Param("x", "matrix_or_number"),
            Param("y", "matrix"),
            Param("z", "matrix_or_number"),
        ),
        returns=MATRIX,
    )
    for name in ("vec_avg", "vec_count", "vec_max", "vec_min", "vec_range", "vec_stddev", "vec_sum"):
        signatures[name] = _unary("vector")
    return signatures


SIGNATURES: dict[str, Signature] = _build_signatures()


def load_operator_catalog(path: str | Path | None = None) -> list[dict]:
    catalog_path = (
        Path(path) if path is not None else Path(__file__).parent / "resources" / "operators_live.json"
    )
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("operator catalog must be a list")
    return data


def signature_names() -> set[str]:
    return set(SIGNATURES)


def _norm_type(value: str) -> str:
    text = str(value).upper()
    return text if text in _TYPE_NAMES else text


def _integer_literal(node: Node) -> int | None:
    sign = 1
    current = node
    while isinstance(current, Unary) and current.op in {"+", "-"}:
        if current.op == "-":
            sign = -sign
        current = current.operand
    if not isinstance(current, Number) or not math.isfinite(current.value) or not current.value.is_integer():
        return None
    return sign * int(current.value)


def _check_kind(
    op: str,
    slot: int | str,
    kind: str,
    node: Node,
    arg_type: str,
    errors: list[str],
    max_lookback: int,
) -> None:
    if arg_type == UNKNOWN:
        return
    if kind == "lookback":
        value = _integer_literal(node)
        if value is None or value < 1 or value > max_lookback:
            errors.append(f"{op}: lookback must be an integer in [1, {max_lookback}]")
        return
    if kind == "int":
        if _integer_literal(node) is None:
            errors.append(f"{op}: argument {slot} expects int, got {arg_type}")
        return
    accepted = _ACCEPTED.get(kind)
    if accepted is None or arg_type not in accepted:
        errors.append(f"{op}: argument {slot} expects {kind}, got {arg_type}")


def _return_type(sig: Signature, arg_types: list[str]) -> str:
    produced = sig.returns
    if callable(produced):
        return produced(arg_types)
    return produced


@dataclass(frozen=True)
class _Ctx:
    max_lookback: int
    allowed: frozenset[str] | None


def _infer(node: Node, env: dict[str, str], errors: list[str], ctx: _Ctx) -> str:
    if isinstance(node, Number):
        return NUMBER
    if isinstance(node, String):
        return STRING
    if isinstance(node, Bool):
        return BOOL
    if isinstance(node, Ident):
        if node.name in SYMBOL_FIELDS:
            errors.append(f"symbol field not allowed: {node.name}")
            return SYMBOL
        if node.name not in env:
            errors.append(f"unknown field: {node.name}")
            return UNKNOWN
        return env[node.name]
    if isinstance(node, Unary):
        arg_type = _infer(node.operand, env, errors, ctx)
        _check_kind(node.op, 1, "matrix_or_number", node.operand, arg_type, errors, ctx.max_lookback)
        return _blend([arg_type])
    if isinstance(node, Binary):
        left = _infer(node.left, env, errors, ctx)
        right = _infer(node.right, env, errors, ctx)
        _check_kind(node.op, 1, "matrix_or_number", node.left, left, errors, ctx.max_lookback)
        _check_kind(node.op, 2, "matrix_or_number", node.right, right, errors, ctx.max_lookback)
        return _blend([left, right])
    if isinstance(node, Ternary):
        types = [
            _infer(node.cond, env, errors, ctx),
            _infer(node.then, env, errors, ctx),
            _infer(node.other, env, errors, ctx),
        ]
        for index, (child, arg_type) in enumerate(
            ((node.cond, types[0]), (node.then, types[1]), (node.other, types[2])),
            start=1,
        ):
            _check_kind("?:", index, "matrix_or_number", child, arg_type, errors, ctx.max_lookback)
        return _blend(types)
    if isinstance(node, Call):
        return _infer_call(node, env, errors, ctx)
    if isinstance(node, Program):
        local = dict(env)
        for name, expr in node.assignments:
            local[name] = _infer(expr, local, errors, ctx)
        return _infer(node.result, local, errors, ctx)
    errors.append(f"unsupported node: {type(node).__name__}")
    return UNKNOWN


def _infer_call(node: Call, env: dict[str, str], errors: list[str], ctx: _Ctx) -> str:
    name = node.name.lower()
    pos_types = [_infer(arg, env, errors, ctx) for arg in node.args]
    kw_types = {key: _infer(value, env, errors, ctx) for key, value in node.kwargs}
    signature = SIGNATURES.get(name)
    if signature is None:
        errors.append(f"unknown operator: {name}")
        return UNKNOWN
    if ctx.allowed is not None and name not in ctx.allowed:
        errors.append(f"operator not allowed: {name}")
    if signature.variadic_kind is not None and not signature.params:
        return _infer_variadic(node, signature, pos_types, kw_types, errors, ctx)
    return _infer_fixed(node, signature, pos_types, kw_types, errors, ctx)


def _infer_variadic(
    node: Call,
    signature: Signature,
    pos_types: list[str],
    kw_types: dict[str, str],
    errors: list[str],
    ctx: _Ctx,
) -> str:
    name = node.name.lower()
    minimum = signature.min_args if signature.min_args is not None else 0
    if len(node.args) < minimum:
        errors.append(f"{name} expects at least {minimum} arguments, got {len(node.args)}")
    kind = signature.variadic_kind or "matrix_or_number"
    arg_types: list[str] = []
    for index, (arg, arg_type) in enumerate(zip(node.args, pos_types), start=1):
        _check_kind(name, index, kind, arg, arg_type, errors, ctx.max_lookback)
        arg_types.append(arg_type)
    for key, value in node.kwargs:
        if key not in signature.keywords:
            errors.append(f"{name}: unknown keyword '{key}'")
            continue
        _check_kind(name, key, signature.keywords[key], value, kw_types[key], errors, ctx.max_lookback)
    return _return_type(signature, arg_types)


def _infer_fixed(
    node: Call,
    signature: Signature,
    pos_types: list[str],
    kw_types: dict[str, str],
    errors: list[str],
    ctx: _Ctx,
) -> str:
    name = node.name.lower()
    params = signature.params
    param_names = {param.name for param in params}
    kw_nodes = dict(node.kwargs)
    for key in kw_nodes:
        if key not in param_names and key not in signature.keywords:
            errors.append(f"{name}: unknown keyword '{key}'")
    if len(node.args) > len(params):
        errors.append(f"{name} expects {len(params)} arguments, got {len(node.args)}")
    bound: dict[str, tuple[Node, str, int | str]] = {}
    for index, param in enumerate(params):
        if index < len(node.args):
            if param.name in kw_nodes and param.name in signature.keywords:
                errors.append(f"{name}: duplicate argument '{param.name}'")
            bound[param.name] = (node.args[index], pos_types[index], index + 1)
        elif param.name in kw_nodes and param.name in signature.keywords:
            bound[param.name] = (kw_nodes[param.name], kw_types[param.name], param.name)
    required = [param for param in params if not param.optional]
    if any(param.name not in bound for param in required) and len(node.args) <= len(params):
        errors.append(f"{name} expects {len(required)} arguments, got {len(node.args)}")
    arg_types: list[str] = []
    for param in params:
        if param.name not in bound:
            continue
        arg_node, arg_type, slot = bound[param.name]
        _check_kind(name, slot, param.kind, arg_node, arg_type, errors, ctx.max_lookback)
        arg_types.append(arg_type)
    for key, kind in signature.keywords.items():
        if key in param_names or key not in kw_nodes:
            continue
        _check_kind(name, key, kind, kw_nodes[key], kw_types[key], errors, ctx.max_lookback)
    if signature.one_of_keywords is not None:
        present = [key for key in signature.one_of_keywords if key in kw_nodes]
        if len(present) != 1:
            errors.append(f"{name}: exactly one of {', '.join(signature.one_of_keywords)} is required")
    for key in signature.required_keywords:
        if key not in kw_nodes:
            errors.append(f"{name}: keyword '{key}' is required")
    return _return_type(signature, arg_types)


def infer_type(node: Node, env: Mapping[str, str]) -> str:
    local = {str(key): _norm_type(value) for key, value in env.items()}
    return _infer(node, local, [], _Ctx(512, None))


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str]
    output_type: str | None
    canonical: str | None
    operators: list[str]
    fields: list[str]
    operator_count: int
    depth: int


class ExpressionValidator:
    def __init__(
        self,
        field_types: Mapping[str, str] | None = None,
        allowed_operators: set[str] | None = None,
        max_lookback: int = 512,
        max_operators: int | None = None,
        max_depth: int | None = None,
        include_default_fields: bool = True,
    ) -> None:
        self._fields = {str(key): _norm_type(value) for key, value in (field_types or {}).items()}
        if allowed_operators is None:
            self.allowed_operators = {str(item["name"]).lower() for item in load_operator_catalog()}
        else:
            self.allowed_operators = {name.lower() for name in allowed_operators}
        self.max_lookback = max_lookback
        self.max_operators = max_operators
        self.max_depth = max_depth
        self.include_default_fields = include_default_fields

    def _environment(self) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.include_default_fields:
            env.update(DEFAULT_FIELD_TYPES)
        env.update(self._fields)
        for name in SYMBOL_FIELDS:
            env[name] = SYMBOL
        return env

    def with_fields(self, extra: Mapping[str, str]) -> ExpressionValidator:
        merged = dict(self._fields)
        merged.update(extra)
        return ExpressionValidator(
            merged,
            allowed_operators=set(self.allowed_operators),
            max_lookback=self.max_lookback,
            max_operators=self.max_operators,
            max_depth=self.max_depth,
            include_default_fields=self.include_default_fields,
        )

    def validate(self, source: str) -> ValidationResult:
        try:
            node = parse(source)
        except ParseError as exc:
            return ValidationResult(False, [f"parse error: {exc}"], None, None, [], [], 0, 0)
        errors: list[str] = []
        output = _infer(node, self._environment(), errors, _Ctx(self.max_lookback, frozenset(self.allowed_operators)))
        count = operator_count(node)
        nested = depth(node)
        if self.max_operators is not None and count > self.max_operators:
            errors.append("too many operators")
        if self.max_depth is not None and nested > self.max_depth:
            errors.append("expression too deep")
        if output != MATRIX and (output != UNKNOWN or not errors):
            errors.append(f"alpha must evaluate to MATRIX, got {output}")
        return ValidationResult(
            ok=not errors,
            errors=errors,
            output_type=output,
            canonical=to_source(node),
            operators=operators_used(node),
            fields=sorted(identifiers(node)),
            operator_count=count,
            depth=nested,
        )


__all__ = [
    "BOOL",
    "DEFAULT_FIELD_TYPES",
    "GROUP",
    "MATRIX",
    "NUMBER",
    "Param",
    "SIGNATURES",
    "STRING",
    "SYMBOL",
    "SYMBOL_FIELDS",
    "Signature",
    "UNKNOWN",
    "VECTOR",
    "ExpressionValidator",
    "ValidationResult",
    "infer_type",
    "load_operator_catalog",
    "signature_names",
]
