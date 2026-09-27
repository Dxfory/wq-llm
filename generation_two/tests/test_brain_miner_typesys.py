"""Typed FASTEXPR validation against the live operator catalog."""

from __future__ import annotations

import pytest

from generation_two.brain_miner.fastexpr import negate, parse
from generation_two.brain_miner.templates import (
    expansion_candidates,
    group_candidates,
    probe_candidates,
    refine_candidates,
)
from generation_two.brain_miner.typesys import (
    DEFAULT_FIELD_TYPES,
    GROUP,
    MATRIX,
    SIGNATURES,
    ExpressionValidator,
    infer_type,
    load_operator_catalog,
    signature_names,
)

FIELDS = {
    "fnd6_lifr": "MATRIX",
    "fnd6_newqeventv110_drltq": "VECTOR",
    "unsystematic_risk_last_360_days": "MATRIX",
}

VALID = [
    "rank(winsorize(ts_backfill(vec_sum(fnd6_newqeventv110_drltq), 120), std=4))",
    "group_rank(ts_rank(winsorize(ts_backfill(fnd6_lifr, 120), std=4), 66), densify(market))",
    'group_neutralize(ts_scale(winsorize(ts_backfill(fnd6_lifr, 120), std=4), 120), densify(bucket(group_rank(cap, sector), range="0.1,1,0.1")))',
    "trade_when(ts_arg_max(volume, 5) == 0, rank(-ts_mean(returns, 5)), -1)",
    "rank(-ts_mean(returns, 5)) + 0.10 * rank(ts_zscore(unsystematic_risk_last_360_days, 60))",
    "ts_regression(returns, ts_delay(returns, 1), 60, lag=0, rettype=2)",
    "if_else(volume > adv20, rank(returns), -rank(returns))",
    "a = ts_mean(close, 5); b = ts_mean(close, 20); rank(a - b)",
]

INVALID = [
    ("log(close, 5)", "expects 1 arguments, got 2"),
    ("ts_mean(close)", "expects 2 arguments, got 1"),
    ("add(close)", "at least 2"),
    ("vec_avg(close)", "expects vector, got MATRIX"),
    ("ts_rank(fnd6_newqeventv110_drltq, 20)", "expects matrix, got VECTOR"),
    ("group_rank(close, volume)", "expects group, got MATRIX"),
    ("self_corr(close)", "unknown operator: self_corr"),
    ("ts_mean(close, 0)", "lookback must be an integer in [1, 512]"),
    ("ts_mean(close, 1000)", "lookback must be an integer in [1, 512]"),
    ("ts_mean(close, 2.5)", "lookback must be an integer in [1, 512]"),
    ("sector", "alpha must evaluate to MATRIX, got GROUP"),
    ("rank(ticker)", "SYMBOL"),
    ("rank(unknown_field_xyz)", "unknown field: unknown_field_xyz"),
    ("winsorize(close, sd=4)", "unknown keyword 'sd'"),
    ("bucket(rank(cap))", "exactly one of range, buckets is required"),
    ("ts_mean(5, 20)", "expects matrix, got NUMBER"),
    ("rank(1)", "expects matrix, got NUMBER"),
    ("group_rank(1, sector)", "expects matrix, got NUMBER"),
    ("ts_mean(close, 1 + 1)", "lookback must be an integer in [1, 512]"),
]

_KINDS = {
    "matrix",
    "vector",
    "group",
    "group_or_matrix",
    "lookback",
    "int",
    "number",
    "string",
    "bool",
    "matrix_or_number",
}


@pytest.fixture
def validator() -> ExpressionValidator:
    return ExpressionValidator(FIELDS)


def test_signatures_cover_catalog():
    catalog = load_operator_catalog()
    names = {op["name"] for op in catalog}
    assert len(catalog) == 82
    assert len(names) == 82
    assert signature_names() == names
    for name, sig in SIGNATURES.items():
        for param in sig.params:
            assert param.kind in _KINDS
        for kind in sig.keywords.values():
            assert kind in _KINDS
        if sig.variadic_kind is not None:
            assert sig.variadic_kind in _KINDS
    assert SIGNATURES["bucket"].one_of_keywords == ("range", "buckets")
    assert SIGNATURES["bucket"].returns == GROUP
    assert SIGNATURES["densify"].returns([GROUP]) == GROUP
    assert SIGNATURES["densify"].returns([MATRIX]) == MATRIX


def test_default_fields_are_the_documented_set():
    assert set(DEFAULT_FIELD_TYPES) == {
        "open",
        "high",
        "low",
        "close",
        "vwap",
        "volume",
        "returns",
        "cap",
        "adv20",
        "sharesout",
        "dividend",
        "split",
        "adjfactor",
        "market",
        "sector",
        "industry",
        "subindustry",
        "exchange",
        "country",
        "currency",
    }
    assert DEFAULT_FIELD_TYPES["close"] == MATRIX
    assert DEFAULT_FIELD_TYPES["sector"] == GROUP


@pytest.mark.parametrize("source", VALID)
def test_valid_expressions(validator: ExpressionValidator, source: str):
    result = validator.validate(source)
    assert result.ok, result.errors
    assert result.output_type == MATRIX
    assert result.canonical
    assert result.canonical == validator.validate(result.canonical).canonical
    assert result.operator_count >= 1
    assert result.depth >= 1


@pytest.mark.parametrize(("source", "fragment"), INVALID)
def test_invalid_expressions(validator: ExpressionValidator, source: str, fragment: str):
    result = validator.validate(source)
    assert not result.ok
    assert any(fragment in error for error in result.errors), result.errors


def test_program_fields_locals_and_metrics(validator: ExpressionValidator):
    result = validator.validate("a = ts_mean(close, 5); b = ts_mean(close, 20); rank(a - b)")
    assert result.ok
    assert result.fields == ["close"]
    assert result.operators == ["rank", "ts_mean"]
    assert result.operator_count == 4
    assert result.depth == 2
    assert result.canonical == "a = ts_mean(close, 5); b = ts_mean(close, 20); rank(a - b)"


def test_more_operator_forms(validator: ExpressionValidator):
    accepted = [
        "log(close)",
        "ts_backfill(close, lookback=20, k=2)",
        "kth_element(close, 5, k=1, ignore=\"NaN\")",
        "hump(close, hump=0.01)",
        "ts_step(1)",
        "add(close, open, filter=true)",
        "power(close, 2)",
        "signed_power(close, 0.5)",
        "group_mean(close, 1, sector)",
        "vector_neut(close, open)",
        'group_rank(close, bucket(rank(cap), buckets="2,5,6"))',
        "ts_mean(close, 512)",
        "Rank(close)",
        "!close",
        "close && open",
        "not(close)",
        "if_else(close > 0, close, -close)",
    ]
    for source in accepted:
        result = validator.validate(source)
        assert result.ok, (source, result.errors)
    numeric = validator.validate("1 + 2")
    assert not numeric.ok
    assert any("got NUMBER" in error for error in numeric.errors)
    local = validator.validate("a = 1; rank(a)")
    assert not local.ok
    assert any("expects matrix, got NUMBER" in error for error in local.errors)


def test_limits_allowlist_fields_and_parse_errors():
    bounded = ExpressionValidator(max_operators=1, max_depth=1, max_lookback=10)
    assert bounded.validate("rank(close)").ok
    too_many = bounded.validate("rank(ts_mean(close, 5))")
    assert not too_many.ok
    assert "too many operators" in too_many.errors
    assert "expression too deep" in too_many.errors
    assert any("in [1, 10]" in error for error in bounded.validate("ts_mean(close, 20)").errors)

    only_rank = ExpressionValidator(allowed_operators={"rank"})
    assert only_rank.validate("rank(close)").ok
    blocked = only_rank.validate("ts_mean(close, 5)")
    assert any("operator not allowed: ts_mean" in error for error in blocked.errors)
    unknown = only_rank.validate("self_corr(close)")
    assert any(error == "unknown operator: self_corr" for error in unknown.errors)

    bare = ExpressionValidator(include_default_fields=False)
    assert any("unknown field: close" in error for error in bare.validate("rank(close)").errors)
    added = bare.with_fields({"close": "matrix", "evt": "VECTOR"})
    assert added.validate("rank(close)").ok
    assert added.validate("vec_sum(evt)").ok
    assert any("unknown field: close" in error for error in bare.validate("rank(close)").errors)

    parsed = ExpressionValidator().validate("(")
    assert parsed.output_type is None
    assert parsed.canonical is None
    assert any(error.startswith("parse error:") for error in parsed.errors)


def test_infer_type_and_template_candidates():
    env = {"close": "MATRIX", "sector": "GROUP"}
    assert infer_type(parse("close + 1"), env) == MATRIX
    assert infer_type(parse("1 + 2"), {}) == "NUMBER"
    assert infer_type(parse("densify(sector)"), env) == GROUP
    assert infer_type(parse("densify(close)"), env) == MATRIX

    validator = ExpressionValidator(
        {"fld_alpha": "MATRIX", "fld_beta": "VECTOR"},
        max_lookback=512,
        max_operators=12,
    )
    base = "winsorize(ts_backfill(fld_alpha, 120), std=4)"
    candidates = (
        probe_candidates("fld_alpha")
        + probe_candidates("fld_beta", "VECTOR")
        + expansion_candidates("fld_alpha", sign=-1)
        + group_candidates(f"ts_rank({base}, 66)")
        + refine_candidates(
            f"ts_rank({base}, 66)",
            ["HIGH_TURNOVER", "LOW_SUB_UNIVERSE_SHARPE", "LOW_SHARPE"],
            turnover=0.5,
            settings={"decay": 6, "neutralization": "SUBINDUSTRY"},
        )
    )
    flipped = negate(f"ts_rank({base}, 66)")
    assert flipped.startswith("-")
    candidates = list(candidates) + group_candidates(flipped)
    for cand in candidates:
        result = validator.validate(cand.expr)
        assert result.ok, (cand.expr, result.errors, result.operator_count)


def test_rules_learned_from_brain_responses():
    validator = ExpressionValidator({"mdl144_predict": "MATRIX", "anl14_high_bvps_fy2": "MATRIX"})
    assert validator.validate("not(vector_neut(mdl144_predict, 100))").ok
    missing_force = validator.validate("jump_decay(ts_zscore(anl14_high_bvps_fy2, 100), 10, sensitivity=0.5)")
    assert not missing_force.ok
    assert any("keyword 'force' is required" in e for e in missing_force.errors)
    assert validator.validate("jump_decay(ts_zscore(anl14_high_bvps_fy2, 100), 10, sensitivity=0.5, force=0.1)").ok
