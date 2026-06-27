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

import build_template_lab_simulation_funnel as funnel_cli
import template_lab_simulation_funnel as funnel
from template_lab_simulation_funnel import (
    build_template_lab_simulation_queue,
    classify_candidate_issue,
    compute_priority_score,
    load_template_lab_candidates,
    render_funnel_summary,
    split_template_lab_simulation_queue,
    validate_candidate_for_simulation,
)


def _candidate(**overrides):
    row = {
        "candidate_id": "tlab_test_001",
        "template_id": "tpl_test",
        "template_signature": "family_test",
        "expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))",
        "economic_theme": "analyst_revision_momentum",
        "economic_rationale": "Synthetic local test candidate.",
        "generation_mode": "exploit",
        "field_family": "analyst_normal_forecast",
        "operator_family": ["rank", "ts_zscore"],
        "lookback_values": [20],
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "neutralization": "SECTOR",
        "decay": 4,
        "truncation": 0.08,
        "source_template_score": 50.0,
        "source_template_status": "insufficient_evidence",
        "source_confidence_score": 0.0,
        "dedup_key": "candh_test",
        "created_at_utc": "1970-01-01T00:00:42Z",
        "submit_alpha_allowed": False,
        "auto_submit_allowed": False,
    }
    row.update(overrides)
    return row


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_loads_template_lab_candidate_pool_style_rows(tmp_path):
    path = tmp_path / "candidates.jsonl"
    _write_jsonl(path, [_candidate()])
    rows = load_template_lab_candidates(path)
    assert len(rows) == 1
    assert rows[0]["candidate_id"] == "tlab_test_001"


def test_rejects_unresolved_placeholders():
    status, reasons = classify_candidate_issue(_candidate(expression="rank(FIELD)"))
    assert status == "rejected"
    assert "unresolved_placeholder" in reasons


def test_rejects_missing_required_settings():
    validation = validate_candidate_for_simulation(_candidate(region=None))
    assert validation["accepted"] is False
    assert "missing_region" in validation["reasons"]


def test_detects_unbalanced_parentheses():
    validation = validate_candidate_for_simulation(_candidate(expression="rank(ts_zscore(field,20)"))
    assert validation["accepted"] is False
    assert "unbalanced_parentheses" in validation["reasons"]


def test_deduplicates_expression_plus_settings():
    rows = [_candidate(candidate_id="a"), _candidate(candidate_id="b")]
    result = build_template_lab_simulation_queue(rows)
    assert len(result["queue"]) == 1
    assert len(result["rejected"]) == 1
    assert result["report"].dedup_skipped_count == 1


def test_accepted_rows_produce_controlled_runner_compatible_schema():
    result = build_template_lab_simulation_queue([_candidate()])
    row = result["queue"][0]
    required = {
        "queue_id",
        "candidate_id",
        "template_id",
        "template_signature",
        "expression",
        "settings",
        "region",
        "universe",
        "delay",
        "neutralization",
        "decay",
        "truncation",
        "auto_submit_allowed",
        "submit_alpha_allowed",
        "submitted_alpha",
        "manual_review_required_before_submit",
        "priority_score",
    }
    assert required <= set(row)
    assert row["queue_id"] == "template_lab_queue_000001"
    assert row["settings"]["language"] == "Fast Expression"
    assert row["settings"]["instrument_type"] == "Equity"
    assert row["auto_submit_allowed"] is False
    assert row["submit_alpha_allowed"] is False


def test_split_chunks_deterministic():
    queue = build_template_lab_simulation_queue(
        [_candidate(candidate_id=f"c{i}", expression=f"rank(ts_zscore(anl10_cpsnormal_increase_fy1,{20+i}))") for i in range(7)]
    )["queue"]
    chunks = split_template_lab_simulation_queue(queue, chunk_size=3)
    assert [len(chunk) for chunk in chunks] == [3, 3, 1]
    assert chunks[0][0]["queue_id"] == "template_lab_queue_000001"


def test_priority_score_deterministic():
    candidate = _candidate()
    first = compute_priority_score(candidate, ["source_template_insufficient_evidence"])
    second = compute_priority_score(candidate, ["source_template_insufficient_evidence"])
    assert first == second


def test_insufficient_evidence_is_not_rejected():
    validation = validate_candidate_for_simulation(_candidate(source_template_status="insufficient_evidence"))
    assert validation["accepted"] is True


def test_dry_run_writes_no_files(tmp_path):
    candidates_path = tmp_path / "candidates.jsonl"
    out_queue = tmp_path / "queue.jsonl"
    chunks_dir = tmp_path / "chunks"
    summary = tmp_path / "summary.md"
    policy = tmp_path / "policy.json"
    _write_jsonl(candidates_path, [_candidate()])

    result = funnel_cli.build_outputs(
        candidates=candidates_path,
        out_queue=out_queue,
        out_chunks_dir=chunks_dir,
        policy_out=policy,
        summary_out=summary,
        dry_run=True,
        allow_warnings=True,
    )

    assert result["report"].accepted_count == 1
    assert not out_queue.exists()
    assert not chunks_dir.exists()
    assert not summary.exists()
    assert not policy.exists()


def test_summary_can_be_generated():
    result = build_template_lab_simulation_queue([_candidate()])
    report = funnel.finalize_report(result["report"], chunk_count=1)
    text = render_funnel_summary(
        report,
        queue_path="generation_two/memory/template_lab_simulation_queue.jsonl",
        chunks_dir="generation_two/memory/template_lab_simulation_chunks",
        summary_path="generation_two/reports/template_lab_simulation_funnel_summary.md",
        dry_run=True,
        chunk_size=5,
    )
    assert "run_controlled_simulation_queue.py" in text
    assert "Submit Alpha remains manual" in text


def test_cli_real_run_writes_temp_files(tmp_path):
    candidates_path = tmp_path / "candidates.jsonl"
    out_queue = tmp_path / "queue.jsonl"
    chunks_dir = tmp_path / "chunks"
    summary = tmp_path / "summary.md"
    policy = tmp_path / "policy.json"
    _write_jsonl(candidates_path, [_candidate(), _candidate(candidate_id="c2", expression="rank(ts_zscore(anl10_cpsnormal_increase_fy1,40))")])

    result = funnel_cli.build_outputs(
        candidates=candidates_path,
        out_queue=out_queue,
        out_chunks_dir=chunks_dir,
        policy_out=policy,
        summary_out=summary,
        chunk_size=1,
        dry_run=False,
        allow_warnings=True,
    )

    assert result["report"].accepted_count == 2
    assert len(_read_jsonl(out_queue)) == 2
    assert len(list(chunks_dir.glob("template_lab_queue_chunk_*.jsonl"))) == 2
    assert policy.exists()
    assert "No WorldQuant API call was made" in summary.read_text(encoding="utf-8")


def test_no_worldquant_api_gui_templategenerator_ollama_openai_imports():
    sources = [
        inspect.getsource(funnel),
        Path(funnel_cli.__file__).read_text(encoding="utf-8"),
    ]
    for source in sources:
        import_lines = [
            line
            for line in source.splitlines()
            if line.lstrip().startswith("import ") or line.lstrip().startswith("from ")
        ]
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
        inspect.getsource(funnel),
        Path(funnel_cli.__file__).read_text(encoding="utf-8"),
    ]
    forbidden = ["/submit_alpha", "/submit-alpha", "submitAlpha", "submit_alpha("]
    for source in sources:
        for token in forbidden:
            assert token not in source
