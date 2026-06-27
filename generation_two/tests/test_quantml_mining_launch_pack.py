import csv
import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_quantml_mining_launch_pack import (
    DEFAULT_QUEUE_SETTINGS,
    build_quantml_mining_launch_pack,
    render_markdown,
    safe_read_jsonl,
    write_csv,
    write_json,
    write_jsonl,
    write_text,
)


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _candidate(idx, template="quantml_high_win_A", score=80.0, **overrides):
    template_suffix = template.rsplit("_", 1)[-1].lower()
    record = {
        "candidate_id": f"{template}_adapted_{idx:04d}",
        "source_template_id": template,
        "adapted_expression": f"rank(ts_rank(field_{template_suffix}_{idx} / equity, 126))",
        "field_mapping": {"PROFIT_FIELD": f"field_{template_suffix}_{idx}", "EQUITY_FIELD": "equity"},
        "template_family": "profitability_quality_trend",
        "economic_thesis": "Test quality thesis",
        "preferred_neutralization": "SUBINDUSTRY",
        "preferred_decay": 0,
        "preferred_truncation": 0.08,
        "priority_score": score,
        "candidate_status": "planned_only",
        "manual_review_required": True,
        "sidecar_only": True,
        "do_not_submit_directly": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
    }
    record.update(overrides)
    return record


def _fixture_candidates():
    records = []
    for template in [
        "quantml_high_win_A",
        "quantml_high_win_B",
        "quantml_high_win_C",
        "quantml_high_win_D",
        "quantml_high_win_E",
        "quantml_high_win_F",
    ]:
        for idx in range(1, 6):
            records.append(_candidate(idx, template=template, score=90 - idx))
    return records


def test_malformed_jsonl_is_skipped_safely(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text('{"ok": 1}\n{bad-json\n[]\n{"ok": 2}\n', encoding="utf-8")

    records, status = safe_read_jsonl(path)

    assert records == [{"ok": 1}, {"ok": 2}]
    assert status["status"] == "ok"
    assert status["malformed_lines"] == 2
    assert status["skipped_lines"] == 2


def test_launch_pack_selects_balanced_quantml_shortlist(tmp_path):
    source = tmp_path / "quantml_adapted_template_candidates.jsonl"
    _write_jsonl(source, _fixture_candidates())

    outputs = build_quantml_mining_launch_pack(
        candidates_path=source,
        max_items=20,
        max_per_template=4,
        seed=42,
    )

    assert len(outputs.shortlist) == 20
    assert len(outputs.queue) == 20
    distribution = outputs.report["selected_template_distribution"]
    assert set(distribution) == {
        "quantml_high_win_A",
        "quantml_high_win_B",
        "quantml_high_win_C",
        "quantml_high_win_D",
        "quantml_high_win_E",
        "quantml_high_win_F",
    }
    assert max(distribution.values()) <= 4
    assert outputs.report["auto_submit_allowed"] is False
    assert outputs.report["sidecar_only"] is True


def test_launch_pack_queue_is_compatible_with_controlled_runner_and_never_submits(tmp_path):
    source = tmp_path / "quantml_adapted_template_candidates.jsonl"
    _write_jsonl(
        source,
        [
            _candidate(
                1,
                template="quantml_high_win_B",
                preferred_neutralization="INDUSTRY",
                preferred_decay=2,
                preferred_truncation=0.05,
            )
        ],
    )

    outputs = build_quantml_mining_launch_pack(candidates_path=source, seed=42)
    row = outputs.queue[0]

    assert row["queue_id"] == "quantml_controlled_queue_0001"
    assert row["expression"] == "rank(ts_rank(field_b_1 / equity, 126))"
    assert row["settings"] == {
        **DEFAULT_QUEUE_SETTINGS,
        "neutralization": "INDUSTRY",
        "decay": 2,
        "truncation": 0.05,
    }
    assert row["status"] == "pending_simulation"
    assert row["auto_submit_allowed"] is False
    assert row["submitted_alpha"] is False
    assert row["manual_review_required_before_submit"] is True
    assert outputs.policy["policy_status"] == "controlled_simulation"
    assert outputs.policy["auto_submit_allowed"] is False
    assert outputs.policy["max_batch_size"] == 10


def test_unsafe_or_duplicate_candidates_are_excluded(tmp_path):
    source = tmp_path / "quantml_adapted_template_candidates.jsonl"
    safe = _candidate(1, template="quantml_high_win_A", adapted_expression="rank(ts_rank(field_a / equity, 126))")
    duplicate = _candidate(2, template="quantml_high_win_B", adapted_expression="rank(ts_rank(field_a / equity, 126))")
    unsafe = _candidate(3, template="quantml_high_win_C", adapted_expression="trade_when(rank(close), close, -1)")
    auto_submit = _candidate(4, template="quantml_high_win_D", auto_submit_allowed=True)
    blocked = _candidate(5, template="quantml_high_win_E", candidate_status="blocked")
    _write_jsonl(source, [safe, duplicate, unsafe, auto_submit, blocked])

    outputs = build_quantml_mining_launch_pack(candidates_path=source, seed=42)

    assert [row["candidate_id"] for row in outputs.shortlist] == [safe["candidate_id"]]
    assert outputs.report["skipped_reasons"]["duplicate_expression"] == 1
    assert outputs.report["skipped_reasons"]["hard_block:trade_when"] == 1
    assert outputs.report["skipped_reasons"]["auto_submit_allowed_not_false"] == 1
    assert outputs.report["skipped_reasons"]["candidate_status_not_planned"] == 1


def test_run_sheet_and_markdown_are_written(tmp_path):
    source = tmp_path / "quantml_adapted_template_candidates.jsonl"
    _write_jsonl(source, [_candidate(1)])
    outputs = build_quantml_mining_launch_pack(candidates_path=source, seed=42)
    out_csv = tmp_path / "run_sheet.csv"
    out_md = tmp_path / "run_sheet.md"

    write_csv(out_csv, outputs.run_sheet_rows)
    write_text(out_md, render_markdown(outputs))

    row = next(csv.DictReader(out_csv.open(encoding="utf-8")))
    markdown = out_md.read_text(encoding="utf-8")
    assert row["task_status"] == "READY_TO_SIMULATE"
    assert row["submit_alpha"] == "NO"
    assert "# QuantML Controlled Mining Launch Pack" in markdown
    assert "Submit Alpha: disabled" in markdown


def test_cli_writes_all_launch_outputs(tmp_path):
    source = tmp_path / "quantml_adapted_template_candidates.jsonl"
    _write_jsonl(source, _fixture_candidates())
    shortlist = tmp_path / "shortlist.jsonl"
    queue = tmp_path / "queue.jsonl"
    policy = tmp_path / "policy.json"
    report = tmp_path / "report.json"
    csv_out = tmp_path / "run_sheet.csv"
    md_out = tmp_path / "run_sheet.md"

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/build_quantml_mining_launch_pack.py",
            "--candidates",
            str(source),
            "--shortlist-out",
            str(shortlist),
            "--queue-out",
            str(queue),
            "--policy-out",
            str(policy),
            "--report-out",
            str(report),
            "--run-sheet-csv",
            str(csv_out),
            "--run-sheet-md",
            str(md_out),
            "--max-items",
            "20",
            "--max-per-template",
            "4",
            "--seed",
            "42",
        ],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        capture_output=True,
        check=True,
    )

    assert "QuantML mining launch pack written" in result.stdout
    assert len([line for line in shortlist.read_text(encoding="utf-8").splitlines() if line.strip()]) == 20
    assert len([line for line in queue.read_text(encoding="utf-8").splitlines() if line.strip()]) == 20
    assert json.loads(policy.read_text(encoding="utf-8"))["auto_submit_allowed"] is False
    assert json.loads(report.read_text(encoding="utf-8"))["selected_count"] == 20
    assert csv_out.exists()
    assert md_out.exists()


def test_tool_has_no_api_submission_or_db_imports():
    source = Path("generation_two/tools/build_quantml_mining_launch_pack.py").read_text(encoding="utf-8")

    forbidden_tokens = [
        "import requests",
        "import sqlite3",
        "backtest_storage",
        "simulator_tester",
        "credential",
        "cookie",
        "session",
        "/submit",
        "/simulations",
    ]
    for token in forbidden_tokens:
        assert token not in source
