import inspect
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

import build_template_lab_balanced_queue as balanced_cli
import template_lab_balanced_selector as balanced
from template_lab_balanced_selector import (
    build_balanced_queue,
    build_evidence,
    build_preflight_report,
    compute_balanced_priority,
    estimate_economic_strength,
    estimate_runtime_cost,
    select_balanced_candidates,
)


def _row(index, **overrides):
    row = {
        "queue_id": f"template_lab_queue_{index:06d}",
        "candidate_id": f"candidate_{index}",
        "template_id": "tpl_quality_001",
        "economic_theme": "cashflow_quality",
        "economic_rationale": "Cash-flow quality can identify firms with durable conversion and less accrual risk across a sector.",
        "field_family": "quality_profitability",
        "expression": "rank(ts_zscore(fnd44_cashflow_accruals,20))",
        "operator_family": ["rank", "ts_zscore"],
        "generation_mode": "exploit",
        "priority_score": 55,
        "warnings": [],
        "submit_alpha_allowed": False,
        "auto_submit_allowed": False,
    }
    row.update(overrides)
    return row


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_economic_theme_ranks_above_pure_price_volume_when_cost_acceptable():
    economic = _row(1)
    price_volume = _row(
        2,
        template_id="tpl_price_volume_001",
        economic_theme="short_term_reversal",
        economic_rationale="Simple price control.",
        field_family="price_volume",
        expression="rank(ts_mean(close,10))",
        operator_family=["rank", "ts_mean"],
    )

    assert estimate_economic_strength(economic) > estimate_economic_strength(price_volume)
    assert compute_balanced_priority(economic).balanced_priority_score > compute_balanced_priority(price_volume).balanced_priority_score


def test_price_volume_share_cap_works():
    rows = [_row(i, field_family="price_volume", economic_theme="short_term_reversal", expression=f"rank(ts_mean(close,{i + 5}))", template_id=f"tpl_pv_{i}") for i in range(1, 9)]
    rows.extend([_row(i + 20, template_id=f"tpl_quality_{i}") for i in range(1, 9)])

    selected = select_balanced_candidates(rows, {}, max_items=8, seed=42, max_price_volume_share=0.25)

    price_count = sum(1 for row in selected if row["field_family"] == "price_volume")
    assert price_count <= 2


def test_price_volume_minimum_control_share_works():
    rows = [_row(i, template_id=f"tpl_quality_{i}") for i in range(1, 9)]
    rows.extend(
        [
            _row(
                i + 20,
                template_id=f"tpl_pv_{i}",
                field_family="price_volume",
                economic_theme="short_term_reversal",
                expression=f"rank(ts_delta(close,{i + 3}))",
            )
            for i in range(1, 5)
        ]
    )

    selected = select_balanced_candidates(rows, {}, max_items=10, seed=42, min_price_volume_share=0.20, max_price_volume_share=0.30)

    price_count = sum(1 for row in selected if row["field_family"] == "price_volume")
    assert price_count >= 2
    assert price_count <= 3


def test_exact_duplicate_expression_settings_removed_and_higher_score_kept():
    weaker = _row(1, queue_id="q_low", generation_mode="mutation")
    stronger = _row(2, queue_id="q_high", generation_mode="exploit")
    built = build_balanced_queue(rows=[weaker, stronger], evidence={}, max_items=2, seed=42)

    assert len(built["selected"]) == 1
    assert built["selected"][0]["queue_id"] == "q_high"
    assert len(built["exact_duplicates_removed"]) == 1


def test_near_duplicate_cap_works():
    rows = [_row(i, queue_id=f"q{i}", expression=f"rank(ts_delta(fnd44_cashflow_accruals,{5 + i % 2}))", candidate_id=f"c{i}") for i in range(1, 8)]

    built = build_balanced_queue(rows=rows, evidence={}, max_items=6, seed=42, max_near_duplicates_per_bucket=2)

    buckets = {}
    for row in built["selected"]:
        buckets[row["near_duplicate_bucket"]] = buckets.get(row["near_duplicate_bucket"], 0) + 1
    assert max(buckets.values()) <= 2


def test_diversity_caps_per_template_and_theme_work():
    rows = [_row(i, template_id="tpl_same", economic_theme="cashflow_quality", candidate_id=f"same_{i}") for i in range(1, 10)]
    rows.extend([_row(i + 20, template_id=f"tpl_other_{i}", economic_theme="analyst_revision_momentum", field_family="analyst_quarterly_forecast") for i in range(1, 5)])

    selected = select_balanced_candidates(rows, {}, max_items=8, seed=42, max_per_template=3, max_per_theme=4)

    assert sum(1 for row in selected if row["template_id"] == "tpl_same") <= 3
    assert sum(1 for row in selected if row["economic_theme"] == "cashflow_quality") <= 4


def test_max_per_field_cap_works():
    rows = [_row(i, queue_id=f"q{i}", candidate_id=f"c{i}", expression=f"rank(ts_delta(fnd44_cashflow_accruals,{5 + i}))") for i in range(1, 8)]
    rows.extend([_row(i + 20, queue_id=f"qa{i}", candidate_id=f"ca{i}", expression=f"rank(ts_delta(anl10_cpsnormal_increase_fy1,{5 + i}))", field_family="analyst_normal_forecast", economic_theme="analyst_revision_momentum") for i in range(1, 4)])

    selected = select_balanced_candidates(rows, {}, max_items=8, seed=42, max_per_field=2)

    assert sum(1 for row in selected if "fnd44_cashflow_accruals" in row["expression"]) <= 2


def test_repeated_low_sharpe_evidence_lowers_priority_but_does_not_retire_template():
    row = _row(1, template_id="tpl_penalized")
    evidence = build_evidence(
        quality_results=[
            {
                "queue_id": row["queue_id"],
                "candidate_id": row["candidate_id"],
                "template_id": row["template_id"],
                "economic_theme": row["economic_theme"],
                "field_family": row["field_family"],
                "expression": row["expression"],
                "gate_decision": "quality_reject",
                "gate_reason": "low_sharpe",
            }
        ]
    )

    clean = compute_balanced_priority(row, {})
    penalized = compute_balanced_priority(row, evidence)

    assert penalized.evidence_penalty > 0
    assert penalized.balanced_priority_score < clean.balanced_priority_score
    assert select_balanced_candidates([row], evidence, max_items=1, seed=42)[0]["template_id"] == "tpl_penalized"


def test_lifecycle_states_do_not_penalize_template():
    row = _row(1)
    evidence = build_evidence(
        quality_results=[
            {
                "template_id": row["template_id"],
                "economic_theme": row["economic_theme"],
                "field_family": row["field_family"],
                "gate_decision": "retry_or_ignore",
                "normalized_status": "poll_once_running",
            }
        ]
    )

    assert evidence["template_penalties"] == {}
    assert compute_balanced_priority(row, evidence).evidence_penalty == 0


def test_expensive_expressions_need_strong_economic_score():
    expensive_weak = _row(
        1,
        economic_theme="short_term_reversal",
        field_family="price_volume",
        expression="rank(ts_regression(ts_corr(close,volume,120),returns,120))",
        operator_family=["rank", "ts_regression", "ts_corr"],
    )
    strong = _row(2, economic_theme="analyst_revision_momentum", field_family="analyst_quarterly_forecast", template_id="tpl_analyst")

    assert estimate_runtime_cost(expensive_weak) > estimate_runtime_cost(strong)
    selected = select_balanced_candidates([expensive_weak, strong], {}, max_items=1, seed=42)
    assert selected[0]["queue_id"] == strong["queue_id"]


def test_output_preserves_original_fields_and_is_deterministic():
    rows = [_row(1), _row(2, template_id="tpl_2", economic_theme="analyst_revision_momentum", field_family="analyst_quarterly_forecast")]

    first = select_balanced_candidates(rows, {}, max_items=2, seed=7)
    second = select_balanced_candidates(rows, {}, max_items=2, seed=7)

    assert first == second
    assert first[0]["candidate_id"]
    assert first[0]["selected_by"] == "balanced_selector_v1"
    assert "balanced_priority_score" in first[0]
    assert "balanced_selector_reasons" in first[0]
    assert "dedup_key" in first[0]
    assert "near_duplicate_bucket" in first[0]
    assert first[0]["control_group_tag"] in {"price_volume_control", "non_price_volume_alpha"}


def test_preflight_report_marks_duplicate_heavy_queue_not_safe():
    selected = [_row(i, expression="rank(close)", field_family="price_volume", economic_theme="short_term_reversal") for i in range(1, 6)]
    report = build_preflight_report(selected, exact_duplicates=[_row(99), _row(98), _row(97)], min_price_volume_share=0.10, max_price_volume_share=0.25)

    assert report["recommended_action"] in {"too_many_duplicates", "too_much_price_volume"}


def test_dry_run_writes_no_files(tmp_path):
    queue = tmp_path / "queue.jsonl"
    out_queue = tmp_path / "balanced.jsonl"
    chunks = tmp_path / "chunks"
    summary = tmp_path / "summary.md"
    _write_jsonl(queue, [_row(1), _row(2, template_id="tpl_2", expression="rank(ts_delta(fnd44_cashflow_accruals,10))")])

    result = balanced_cli.build_outputs(
        queue=queue,
        candidate_pool=tmp_path / "missing_candidates.jsonl",
        scorecard=tmp_path / "missing_scorecard.jsonl",
        quality_results=tmp_path / "missing_quality.jsonl",
        state=tmp_path / "missing_state.jsonl",
        out_queue=out_queue,
        out_chunks_dir=chunks,
        summary_out=summary,
        max_items=2,
        dry_run=True,
    )

    assert len(result["selected"]) == 2
    assert not out_queue.exists()
    assert not chunks.exists()
    assert not summary.exists()


def test_no_worldquant_api_gui_templategenerator_ollama_openai_imports():
    sources = [inspect.getsource(balanced), Path(balanced_cli.__file__).read_text(encoding="utf-8")]
    for source in sources:
        imports = "\n".join(
            line for line in source.splitlines() if line.lstrip().startswith("import ") or line.lstrip().startswith("from ")
        ).lower()
        assert "templategenerator" not in imports
        assert "template_generator" not in imports
        assert "ollama" not in imports
        assert "openai" not in imports
        assert "gui" not in imports
        assert "requests" not in imports
        assert "sqlite3" not in imports
        assert "api.worldquantbrain.com" not in source


def test_no_submit_alpha_endpoint_string():
    sources = [inspect.getsource(balanced), Path(balanced_cli.__file__).read_text(encoding="utf-8")]
    for source in sources:
        for token in ["/submit_alpha", "/submit-alpha", "submitAlpha", "submit_alpha("]:
            assert token not in source
