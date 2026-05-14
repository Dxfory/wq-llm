import json
import re
from collections import Counter

from generation_two.core.controlled_ts_expression_builder import ControlledTsExpressionBuilder
from generation_two.core.result_aware_generation import (
    ALLOWED_PHASE_C_TS_OPERATORS,
    PHASE_C_HEAVY_OPERATORS,
    PHASE_C_LIGHT_OPERATORS,
    PhaseCOperatorBudgetAllocator,
)
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats


def _enable_phase_c(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")


def _clear_budget_env(monkeypatch):
    for name in (
        "WQ_PHASE_C_LIGHT_SHARE",
        "WQ_PHASE_C_HEAVY_SHARE",
        "WQ_PHASE_C_RANDOM_SHARE",
        "WQ_PHASE_C_HEAVY_MIN_SHARE",
        "WQ_PHASE_C_HEAVY_MAX_SHARE",
        "WQ_PHASE_C_TS_CORR_SHARE",
        "WQ_PHASE_C_TS_COVARIANCE_SHARE",
        "WQ_PHASE_C_TS_REGRESSION_SHARE",
    ):
        monkeypatch.delenv(name, raising=False)


def _op(name):
    return {"name": name, "definition": f"{name}(input1)", "description": ""}


def _ops():
    unsafe = ["self_corr", "ts_backfill", "bucket", "trade_when", "reduce_avg", "group_rank", "vec_avg", "power"]
    return [_op(name) for name in sorted(ALLOWED_PHASE_C_TS_OPERATORS)] + [_op(name) for name in unsafe]


def _field(field_id, field_type="matrix"):
    return {"id": field_id, "type": field_type}


def _fields():
    return [
        _field("sales_growth"),
        _field("assets_total"),
        _field("returns_20d"),
        _field("model_score"),
        _field("cashflow_margin"),
        _field("eps_revision"),
    ]


def _operator(expression):
    match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression or "")
    return match.group(1) if match else ""


def _memory_record(operator, sharpe=2.0):
    fields = ["sales_growth", "assets_total"] if operator in PHASE_C_HEAVY_OPERATORS else ["sales_growth"]
    expression = (
        f"{operator}(sales_growth, assets_total, 20)"
        if operator in PHASE_C_HEAVY_OPERATORS
        else f"{operator}(sales_growth, 20)"
    )
    return {
        "alpha_key": expression,
        "expression": expression,
        "metrics": {"sharpe": sharpe},
        "features": {
            "operators": [operator],
            "fields": fields,
            "lookbacks": [20],
            "template_family": "pairwise_relationship" if operator in PHASE_C_HEAVY_OPERATORS else "time_series_rank",
            "field_families": ["fundamental_income"],
        },
        "labels": {"quality_tag": "elite", "reverse_candidate": False},
    }


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def test_default_budget_produces_light_dominant_lane_selection(monkeypatch):
    _clear_budget_env(monkeypatch)
    allocator = PhaseCOperatorBudgetAllocator()
    counts = Counter()

    for _ in range(100):
        _operator_name, lane = allocator.choose_operator(ALLOWED_PHASE_C_TS_OPERATORS)
        counts[lane] += 1

    assert counts["light"] == 70
    assert counts["heavy"] == 20
    assert counts["random"] == 10


def test_heavy_lane_is_preserved_but_capped(monkeypatch):
    _clear_budget_env(monkeypatch)
    monkeypatch.setenv("WQ_PHASE_C_LIGHT_SHARE", "0.50")
    monkeypatch.setenv("WQ_PHASE_C_HEAVY_SHARE", "0.80")
    monkeypatch.setenv("WQ_PHASE_C_RANDOM_SHARE", "0.10")
    stats = get_runtime_generation_stats()
    stats.reset()

    allocator = PhaseCOperatorBudgetAllocator()

    assert round(allocator.lane_shares["heavy"], 2) == 0.35
    snapshot = stats.snapshot()
    assert snapshot["phase_c_heavy_budget_capped"] >= 1
    assert snapshot["phase_c_heavy_budget_preserved"] >= 1


def test_env_vars_can_override_light_heavy_random_shares(monkeypatch):
    _clear_budget_env(monkeypatch)
    monkeypatch.setenv("WQ_PHASE_C_LIGHT_SHARE", "0.60")
    monkeypatch.setenv("WQ_PHASE_C_HEAVY_SHARE", "0.30")
    monkeypatch.setenv("WQ_PHASE_C_RANDOM_SHARE", "0.10")
    allocator = PhaseCOperatorBudgetAllocator()
    counts = Counter()

    for _ in range(100):
        _operator_name, lane = allocator.choose_operator(ALLOWED_PHASE_C_TS_OPERATORS)
        counts[lane] += 1

    assert counts["light"] == 60
    assert counts["heavy"] == 30
    assert counts["random"] == 10


def test_invalid_env_vars_fall_back_safely(monkeypatch):
    _clear_budget_env(monkeypatch)
    monkeypatch.setenv("WQ_PHASE_C_LIGHT_SHARE", "bad")
    monkeypatch.setenv("WQ_PHASE_C_HEAVY_SHARE", "-1")
    monkeypatch.setenv("WQ_PHASE_C_RANDOM_SHARE", "0.10")
    stats = get_runtime_generation_stats()
    stats.reset()

    allocator = PhaseCOperatorBudgetAllocator()

    assert allocator.lane_shares == {"light": 0.70, "heavy": 0.20, "random": 0.10}
    assert stats.snapshot()["phase_c_operator_budget_fallback"] >= 1


def test_result_aware_memory_cannot_force_heavy_operators_to_dominate(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    _clear_budget_env(monkeypatch)
    memory_dir = tmp_path / "memory"
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_memory_record("ts_corr", sharpe=3.0)])
    _write_jsonl(memory_dir / "bad_patterns.jsonl", [])
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    emitted = [builder.build() for _ in range(60)]
    counts = Counter("heavy" if _operator(expression) in PHASE_C_HEAVY_OPERATORS else "light" for expression in emitted if expression)

    assert counts["heavy"] <= 18
    assert counts["light"] > counts["heavy"]


def test_heavy_lane_internal_operator_distribution_works(monkeypatch):
    _clear_budget_env(monkeypatch)
    monkeypatch.setenv("WQ_PHASE_C_LIGHT_SHARE", "0")
    monkeypatch.setenv("WQ_PHASE_C_HEAVY_SHARE", "1")
    monkeypatch.setenv("WQ_PHASE_C_RANDOM_SHARE", "0")
    allocator = PhaseCOperatorBudgetAllocator()
    counts = Counter()

    for _ in range(100):
        operator, lane = allocator.choose_operator(PHASE_C_HEAVY_OPERATORS)
        assert lane == "heavy"
        counts[operator] += 1

    assert counts["ts_corr"] == 45
    assert counts["ts_covariance"] == 30
    assert counts["ts_regression"] == 25


def test_all_emitted_operators_remain_phase_c_whitelisted(monkeypatch):
    _enable_phase_c(monkeypatch)
    _clear_budget_env(monkeypatch)
    monkeypatch.delenv("WQ_RESULT_AWARE_GENERATION", raising=False)
    builder = ControlledTsExpressionBuilder(_ops(), _fields())

    expressions = [builder.build() for _ in range(40)]
    operators = {_operator(expression) for expression in expressions if expression}

    assert operators
    assert operators.issubset(ALLOWED_PHASE_C_TS_OPERATORS)


def test_flags_off_default_behavior_remains_compatible(monkeypatch):
    _enable_phase_c(monkeypatch)
    _clear_budget_env(monkeypatch)
    monkeypatch.delenv("WQ_RESULT_AWARE_GENERATION", raising=False)
    builder = ControlledTsExpressionBuilder([_op("ts_rank")], [_field("sales_growth")])

    assert builder.result_aware_advisor is None
    assert builder.build() == "ts_rank(sales_growth, 20)"


def test_no_unsafe_operators_are_emitted(monkeypatch):
    _enable_phase_c(monkeypatch)
    _clear_budget_env(monkeypatch)
    builder = ControlledTsExpressionBuilder(_ops(), _fields())

    expressions = [builder.build() for _ in range(30)]

    assert all(expression for expression in expressions)
    assert not any(
        unsafe in expression
        for expression in expressions
        for unsafe in ("self_corr", "ts_backfill", "bucket", "trade_when", "reduce_", "group_", "vec_", "power", "quantile")
    )
