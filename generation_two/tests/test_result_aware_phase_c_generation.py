import json
import re

from generation_two.core.controlled_ts_expression_builder import ControlledTsExpressionBuilder
from generation_two.core.result_aware_generation import (
    ALLOWED_PHASE_C_TS_OPERATORS,
    ResultAwarePhaseCAdvisor,
    is_result_aware_generation_enabled,
)
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats


def _enable_phase_c(monkeypatch):
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")


def _op(name):
    return {"name": name, "definition": f"{name}(input1)", "description": ""}


def _ops():
    return [_op(name) for name in sorted(ALLOWED_PHASE_C_TS_OPERATORS)] + [
        _op("reverse"),
        _op("subtract"),
        _op("self_corr"),
        _op("ts_backfill"),
        _op("bucket"),
        _op("reduce_avg"),
    ]


def _field(field_id, field_type="matrix"):
    return {"id": field_id, "type": field_type}


def _fields():
    return [
        _field("sales_growth"),
        _field("assets_total"),
        _field("returns_20d"),
        _field("model_score"),
    ]


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            if isinstance(record, str):
                handle.write(record + "\n")
            else:
                handle.write(json.dumps(record) + "\n")


def _memory_record(
    *,
    expression="ts_rank(sales_growth, 20)",
    sharpe=1.2,
    operators=None,
    fields=None,
    lookbacks=None,
    template_family="time_series_rank",
    quality_tag="elite",
    reverse_candidate=False,
):
    return {
        "alpha_key": expression,
        "expression": expression,
        "metrics": {"sharpe": sharpe},
        "features": {
            "operators": operators or ["ts_rank"],
            "fields": fields or ["sales_growth"],
            "lookbacks": lookbacks or [20],
            "template_family": template_family,
            "field_families": ["fundamental_income"],
        },
        "labels": {
            "quality_tag": quality_tag,
            "reverse_candidate": reverse_candidate,
        },
    }


def test_no_memory_files_safe_fallback(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(tmp_path / "missing_memory"))
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    expression = builder.build()

    assert expression
    assert "OPERATOR" not in expression
    assert stats.snapshot()["rejection_reason_counts"]["result_aware_fallback_to_deterministic"] >= 1


def test_empty_memory_safe_fallback(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = tmp_path / "memory"
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [])
    _write_jsonl(memory_dir / "bad_patterns.jsonl", [])
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))

    builder = ControlledTsExpressionBuilder(_ops(), _fields())

    assert builder.build()


def test_malformed_jsonl_lines_are_skipped(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = tmp_path / "memory"
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        ["{bad json", _memory_record(operators=["ts_delta"], fields=["assets_total"], lookbacks=[10])],
    )
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))

    advisor = ResultAwarePhaseCAdvisor(memory_dir).load()

    assert len(advisor.records) == 1
    assert advisor.operator_weights["ts_delta"] > 0


def test_flag_unset_keeps_deterministic_behavior(monkeypatch, tmp_path):
    monkeypatch.delenv("WQ_RESULT_AWARE_GENERATION", raising=False)
    monkeypatch.setenv("WQ_EXPR_PHASE", "C")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(tmp_path / "memory"))

    builder = ControlledTsExpressionBuilder([_op("ts_rank")], [_field("sales_growth")])

    assert not is_result_aware_generation_enabled()
    assert builder.result_aware_advisor is None
    assert builder.build() == "ts_rank(sales_growth, 20)"


def test_flag_enabled_loads_memory(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = tmp_path / "memory"
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_memory_record()])
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    expression = builder.build()

    assert expression
    reasons = stats.snapshot()["rejection_reason_counts"]
    assert reasons["result_aware_enabled"] >= 1
    assert reasons["result_aware_memory_loaded"] >= 1
    assert reasons["result_aware_memory_records"] == 1


def test_positive_sharpe_boosts_operator_field_and_lookback(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = tmp_path / "memory"
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [
            _memory_record(
                expression="ts_delta(assets_total, 10)",
                sharpe=1.5,
                operators=["ts_delta"],
                fields=["assets_total"],
                lookbacks=[10],
                template_family="momentum_delta",
                quality_tag="elite",
            )
        ],
    )
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    expression = builder.build()

    assert expression == "ts_delta(assets_total, 10)"


def test_bad_patterns_reduce_or_skip_bad_patterns(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = tmp_path / "memory"
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [
            _memory_record(expression="ts_rank(sales_growth, 20)", operators=["ts_rank"], sharpe=1.4),
            _memory_record(
                expression="ts_delta(assets_total, 10)",
                operators=["ts_delta"],
                fields=["assets_total"],
                lookbacks=[10],
                sharpe=0.8,
                quality_tag="promising",
            ),
        ],
    )
    _write_jsonl(
        memory_dir / "bad_patterns.jsonl",
        [{"pattern_scope": "operator", "pattern_value": "ts_rank", "count": 3, "avg_sharpe": -0.4}],
    )
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    expression = builder.build()

    assert expression.startswith("ts_delta(")


def test_generated_expressions_remain_phase_c_whitelisted(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = tmp_path / "memory"
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [
            _memory_record(
                expression="self_corr(sales_growth, assets_total, 20)",
                sharpe=2.0,
                operators=["self_corr"],
                fields=["sales_growth", "assets_total"],
                lookbacks=[20],
            ),
            _memory_record(
                expression="ts_corr(sales_growth, assets_total, 30)",
                sharpe=1.0,
                operators=["ts_corr"],
                fields=["sales_growth", "assets_total"],
                lookbacks=[30],
                template_family="pairwise_relationship",
            ),
        ],
    )
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    expression = builder.build()
    operators = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression))

    assert operators.issubset(ALLOWED_PHASE_C_TS_OPERATORS)
    assert not any(
        unsafe in expression
        for unsafe in ("self_corr", "ts_backfill", "bucket", "reduce_", "group_", "vec_", "power", "quantile")
    )


def test_duplicates_from_memory_are_avoided(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = tmp_path / "memory"
    _write_jsonl(memory_dir / "alpha_memory_bank.jsonl", [_memory_record()])
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    builder.generated_expressions.add("ts_rank(sales_growth, 20)")
    expression = builder.build()

    assert expression != "ts_rank(sales_growth, 20)"
    assert expression.startswith("ts_rank(")


def test_reverse_candidates_recognized_but_not_unsafe_emitted(monkeypatch, tmp_path):
    _enable_phase_c(monkeypatch)
    memory_dir = tmp_path / "memory"
    _write_jsonl(
        memory_dir / "alpha_memory_bank.jsonl",
        [
            _memory_record(
                expression="reverse(ts_delta(sales_growth, 20))",
                sharpe=-0.8,
                operators=["reverse", "ts_delta"],
                fields=["sales_growth"],
                lookbacks=[20],
                quality_tag="reverse_candidate",
                reverse_candidate=True,
            )
        ],
    )
    monkeypatch.setenv("WQ_RESULT_AWARE_GENERATION", "1")
    monkeypatch.setenv("WQ_ALPHA_MEMORY_DIR", str(memory_dir))
    stats = get_runtime_generation_stats()
    stats.reset()

    builder = ControlledTsExpressionBuilder(_ops(), _fields())
    expression = builder.build()

    assert "reverse(" not in expression
    assert stats.snapshot()["rejection_reason_counts"]["result_aware_reverse_candidate_seen"] >= 1
