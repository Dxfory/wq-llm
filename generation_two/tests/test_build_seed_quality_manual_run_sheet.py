import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

MODULE_PATH = Path("generation_two/tools/build_seed_quality_manual_run_sheet.py")
SPEC = importlib.util.spec_from_file_location("build_seed_quality_manual_run_sheet", MODULE_PATH)
assert SPEC is not None
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

(
    CSV_COLUMNS,
    RESULT_COLUMNS,
    build_manual_run_sheet,
    render_markdown,
    safe_read_jsonl,
    write_csv,
    write_text,
) = (
    MODULE.CSV_COLUMNS,
    MODULE.RESULT_COLUMNS,
    MODULE.build_manual_run_sheet,
    MODULE.render_markdown,
    MODULE.safe_read_jsonl,
    MODULE.write_csv,
    MODULE.write_text,
)


def _paths(tmp_path):
    return {
        "queue": tmp_path / "seed_quality_safe_sim_queue.jsonl",
        "policy": tmp_path / "generation_policy.json",
    }


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _queue_record(**overrides):
    record = {
        "safe_queue_id": "seed_quality_safe_queue_0001",
        "plan_id": "seed_quality_plan_0001",
        "source_alpha_id": "alpha_a",
        "source_expression": "ts_rank(field_a, 10)",
        "proposed_variant_expression": "ts_rank(field_a, 20)",
        "variant_type": "lookback_10_to_20",
        "primary_field_family": "analyst yearly forecast",
        "structure_family_key": "ts_rank(FAMILY,LB_10)",
        "quality_score": 0.8,
        "risk_score": 0.2,
        "safety_validation_status": "safe_to_test_later",
        "do_not_submit_directly": True,
        "simulation_required": True,
        "manual_review_required": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
    }
    record.update(overrides)
    return record


def _write_fixture(paths, records=None, policy=None, extra_lines=None):
    if records is None:
        records = [_queue_record()]
    if policy is None:
        policy = {"policy_status": "blocked", "delay_generation_integration": True}
    _write_jsonl(paths["queue"], records, extra_lines=extra_lines)
    paths["policy"].write_text(json.dumps(policy), encoding="utf-8")


def test_missing_queue_handled_safely(tmp_path):
    paths = _paths(tmp_path)
    paths["policy"].write_text("{}", encoding="utf-8")

    rows, summary = build_manual_run_sheet(paths=paths, seed=42)

    assert rows == []
    assert summary["input_file_status"]["queue"]["status"] == "missing"
    assert summary["task_count"] == 0
    assert any("queue is missing" in warning for warning in summary["risk_warnings"])


def test_malformed_jsonl_skipped_safely(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text('{"ok": 1}\n{bad-json\n[]\n{"ok": 2}\n', encoding="utf-8")

    records, status = safe_read_jsonl(path)

    assert records == [{"ok": 1}, {"ok": 2}]
    assert status["malformed_lines"] == 2
    assert status["skipped_lines"] == 2


def test_valid_queue_creates_csv_and_markdown(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(
        paths,
        [
            _queue_record(safe_queue_id="seed_quality_safe_queue_0002", source_alpha_id="alpha_b"),
            _queue_record(safe_queue_id="seed_quality_safe_queue_0001", source_alpha_id="alpha_a"),
        ],
    )
    out_csv = tmp_path / "run_sheet.csv"
    out_md = tmp_path / "run_sheet.md"

    rows, summary = build_manual_run_sheet(paths=paths, seed=42)
    write_csv(out_csv, rows)
    write_text(out_md, render_markdown(rows, summary))

    decoded = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    markdown = out_md.read_text(encoding="utf-8")
    assert len(rows) == 2
    assert decoded[0]["safe_queue_id"] == "seed_quality_safe_queue_0001"
    assert "# Seed Quality Manual WQ Run Sheet" in markdown
    assert "Simulate only, do not Submit Alpha" in markdown


def test_result_fields_are_blank(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)

    rows, _ = build_manual_run_sheet(paths=paths, seed=42)

    for column in [
        "variant_sharpe",
        "variant_fitness",
        "variant_returns",
        "variant_turnover",
        "variant_drawdown",
        "variant_margin",
        "variant_long_count",
        "variant_short_count",
        "manual_notes",
    ]:
        assert rows[0][column] == ""


def test_variant_status_pending(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)

    rows, _ = build_manual_run_sheet(paths=paths, seed=42)

    assert rows[0]["task_status"] == "READY_TO_SIMULATE"
    assert rows[0]["variant_status"] == "pending_manual_entry"


def test_policy_blocked_warning_included(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, policy={"policy_status": "blocked"})

    rows, summary = build_manual_run_sheet(paths=paths, seed=42)
    markdown = render_markdown(rows, summary)

    assert any("policy blocked" in warning for warning in summary["risk_warnings"])
    assert "policy blocked; manual simulation only; do not integrate generation." in markdown


def test_default_wq_settings(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)

    rows, _ = build_manual_run_sheet(paths=paths, seed=42)

    assert rows[0]["language"] == "Fast Expression"
    assert rows[0]["instrument_type"] == "Equity"
    assert rows[0]["region"] == "USA"
    assert rows[0]["universe"] == "TOP3000"
    assert rows[0]["delay"] == 1
    assert rows[0]["neutralization"] == "SECTOR"
    assert rows[0]["decay"] == 0
    assert rows[0]["pasteurization"] == "On"
    assert rows[0]["truncation"] == 0.08


def test_missing_required_queue_fields_skipped(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(
        paths,
        [
            _queue_record(safe_queue_id=None),
            _queue_record(source_alpha_id=None),
            _queue_record(proposed_variant_expression=None),
        ],
    )

    rows, summary = build_manual_run_sheet(paths=paths, seed=42)

    assert rows == []
    assert summary["skipped_reasons"]["missing_safe_queue_id"] == 1
    assert summary["skipped_reasons"]["missing_source_alpha_id"] == 1
    assert summary["skipped_reasons"]["missing_proposed_variant_expression"] == 1


def test_max_items_respected(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(
        paths,
        [
            _queue_record(safe_queue_id="seed_quality_safe_queue_0001"),
            _queue_record(safe_queue_id="seed_quality_safe_queue_0002"),
        ],
    )

    rows, summary = build_manual_run_sheet(paths=paths, max_items=1, seed=42)

    assert len(rows) == 1
    assert summary["skipped_reasons"]["not_selected_due_to_max_items"] == 1


def test_deterministic_output_with_seed(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)

    first_rows, first_summary = build_manual_run_sheet(paths=paths, seed=42)
    second_rows, second_summary = build_manual_run_sheet(paths=paths, seed=42)

    assert first_rows == second_rows
    assert first_summary == second_summary
    assert first_summary["generated_at"] == "1970-01-01T00:00:00+00:00"


def test_csv_columns_are_complete(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)
    out_csv = tmp_path / "run_sheet.csv"

    rows, _ = build_manual_run_sheet(paths=paths, seed=42)
    write_csv(out_csv, rows)

    header = out_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == CSV_COLUMNS


def test_entry_csv_same_content_as_run_sheet(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)
    out_csv = tmp_path / "run_sheet.csv"
    entry_csv = tmp_path / "entry.csv"

    rows, _ = build_manual_run_sheet(paths=paths, seed=42)
    write_csv(out_csv, rows)
    write_csv(entry_csv, rows)

    assert out_csv.read_text(encoding="utf-8") == entry_csv.read_text(encoding="utf-8")


def test_markdown_result_fields_include_variant_status(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)

    rows, summary = build_manual_run_sheet(paths=paths, seed=42)
    markdown = render_markdown(rows, summary)

    assert "variant_status" in RESULT_COLUMNS
    assert "- variant_status" in markdown


def test_tool_has_no_api_submission_simulation_or_db_runtime_imports():
    source = Path("generation_two/tools/build_seed_quality_manual_run_sheet.py").read_text(encoding="utf-8")

    forbidden_tokens = [
        "requests",
        "sqlite3",
        "backtest_storage",
        "simulator_tester",
        "credential",
        "cookie",
        "session",
    ]
    for token in forbidden_tokens:
        assert token not in source


def test_cli_writes_outputs_without_runtime_side_effects(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)
    out_csv = tmp_path / "seed_quality_manual_run_sheet.csv"
    out_md = tmp_path / "seed_quality_manual_run_sheet.md"
    entry_csv = tmp_path / "seed_quality_result_entry.csv"
    command = [
        sys.executable,
        "generation_two/tools/build_seed_quality_manual_run_sheet.py",
        "--queue",
        str(paths["queue"]),
        "--policy",
        str(paths["policy"]),
        "--out-csv",
        str(out_csv),
        "--out-md",
        str(out_md),
        "--entry-csv",
        str(entry_csv),
        "--max-items",
        "20",
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Seed quality manual run sheet CSV written" in result.stdout
    assert out_csv.exists()
    assert out_md.exists()
    assert entry_csv.exists()
    row = next(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert row["variant_status"] == "pending_manual_entry"
