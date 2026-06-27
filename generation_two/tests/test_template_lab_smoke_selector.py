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

import build_template_lab_smoke_queue as smoke_cli
import template_lab_smoke_selector as smoke
from template_lab_smoke_selector import (
    compute_smoke_priority,
    estimate_expression_complexity,
    select_smoke_candidates,
)


def _row(**overrides):
    row = {
        "queue_id": "template_lab_queue_000001",
        "candidate_id": "cand_1",
        "template_id": "tpl_simple",
        "expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))",
        "generation_mode": "exploit",
        "priority_score": 50,
        "decay": 4,
        "warnings": [],
    }
    row.update(overrides)
    return row


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_simple_expression_ranks_ahead_of_complex_expression():
    simple = _row(queue_id="simple")
    complex_row = _row(
        queue_id="complex",
        expression="rank(ts_min(ts_zscore(mdl140_qes_sinc_comp,10),60))",
    )
    selected = select_smoke_candidates([complex_row, simple], max_items=2)
    assert selected[0]["queue_id"] == "simple"


def test_mdl_qes_field_penalty_works():
    simple = estimate_expression_complexity("rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))")
    heavy = estimate_expression_complexity("rank(ts_zscore(mdl140_qes_sinc_comp,20))")
    assert heavy.heavy_field_penalty > simple.heavy_field_penalty
    assert heavy.complexity_score > simple.complexity_score


def test_expensive_operator_penalty_works():
    cheap = estimate_expression_complexity("rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))")
    expensive = estimate_expression_complexity("rank(ts_regression(anl10_cpsnormal_increase_fy1,returns,120))")
    assert expensive.expensive_operator_penalty > cheap.expensive_operator_penalty


def test_long_lookback_penalty_works():
    short = estimate_expression_complexity("rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))")
    long = estimate_expression_complexity("rank(ts_zscore(anl10_cpsnormal_increase_fy1,252))")
    assert long.complexity_score > short.complexity_score


def test_warnings_reduce_smoke_priority():
    clean = compute_smoke_priority(_row()).smoke_priority_score
    warned = compute_smoke_priority(_row(warnings=["decay_zero_turnover_risk", "very_short_lookback_turnover_risk"])).smoke_priority_score
    assert warned < clean


def test_exploit_ranks_ahead_of_exploration_when_otherwise_similar():
    exploit = compute_smoke_priority(_row(generation_mode="exploit")).smoke_priority_score
    explore = compute_smoke_priority(_row(generation_mode="exploration", warnings=["exploration_mode"])).smoke_priority_score
    assert exploit > explore


def test_output_preserves_original_queue_fields():
    row = _row(custom_field="preserved")
    selected = select_smoke_candidates([row], max_items=1)
    assert selected[0]["custom_field"] == "preserved"
    assert selected[0]["smoke_rank"] == 1
    assert "estimated_simulation_cost" in selected[0]


def test_dry_run_writes_no_files(tmp_path):
    queue = tmp_path / "queue.jsonl"
    out_queue = tmp_path / "smoke.jsonl"
    chunks = tmp_path / "chunks"
    summary = tmp_path / "summary.md"
    _write_jsonl(queue, [_row()])
    result = smoke_cli.build_outputs(queue=queue, out_queue=out_queue, out_chunks_dir=chunks, summary_out=summary, dry_run=True)
    assert len(result["selected"]) == 1
    assert not out_queue.exists()
    assert not chunks.exists()
    assert not summary.exists()


def test_deterministic_output_with_fixed_seed():
    rows = [_row(queue_id=f"q{i}", expression=f"rank(ts_zscore(anl10_cpsnormal_increase_fy1,{20+i}))") for i in range(5)]
    first = select_smoke_candidates(rows, max_items=3, seed=42)
    second = select_smoke_candidates(rows, max_items=3, seed=42)
    assert first == second


def test_no_worldquant_api_gui_templategenerator_ollama_openai_imports():
    sources = [
        inspect.getsource(smoke),
        Path(smoke_cli.__file__).read_text(encoding="utf-8"),
    ]
    for source in sources:
        import_lines = [line for line in source.splitlines() if line.lstrip().startswith("import ") or line.lstrip().startswith("from ")]
        imports = "\n".join(import_lines).lower()
        assert "templategenerator" not in imports
        assert "template_generator" not in imports
        assert "ollama" not in imports
        assert "openai" not in imports
        assert "gui" not in imports
        assert "requests" not in imports
        assert "sqlite3" not in imports
        assert "api.worldquantbrain.com" not in source


def test_no_submit_alpha_endpoint_string():
    sources = [
        inspect.getsource(smoke),
        Path(smoke_cli.__file__).read_text(encoding="utf-8"),
    ]
    forbidden = ["/submit_alpha", "/submit-alpha", "submitAlpha", "submit_alpha("]
    for source in sources:
        for token in forbidden:
            assert token not in source
