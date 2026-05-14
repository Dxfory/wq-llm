import csv
import json
from pathlib import Path

from generation_two.tools.export_settings_variant_result_csv import CSV_COLUMNS, export_rows, write_csv
from generation_two.tools.import_settings_variant_result_csv import import_results, write_jsonl


def _write_jsonl(path: Path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _template_row(**overrides):
    row = {
        "queue_id": "queue_0001",
        "alpha_id": "alpha_1",
        "source_run_plan_id": "run_1",
        "expression": "rank(close)",
        "template": "rank(close)",
        "current_settings": {"decay": 0, "neutralization": "INDUSTRY"},
        "proposed_settings": {"decay": 5, "neutralization": "SECTOR", "pasteurization": "Off", "truncation": 0.03},
        "baseline_quality_score": 0.5,
        "baseline_risk_score": 0.4,
        "baseline_sharpe": 0.7,
        "baseline_fitness": 0.3,
        "baseline_returns": 0.02,
        "baseline_turnover": 0.2,
        "variant_sharpe": None,
        "variant_fitness": None,
        "variant_returns": None,
        "variant_turnover": None,
        "variant_drawdown": None,
        "variant_margin": None,
        "variant_long_count": None,
        "variant_short_count": None,
        "variant_status": "pending_manual_entry",
        "manual_notes": "",
        "result_source": "manual",
        "created_at": "1970-01-01T00:00:00+00:00",
    }
    row.update(overrides)
    return row


def _write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_csv_export_creates_expected_columns(tmp_path):
    template = tmp_path / "template.jsonl"
    out = tmp_path / "entry.csv"
    _write_jsonl(template, [_template_row()])

    rows, summary = export_rows(template)
    write_csv(out, rows)

    with out.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == CSV_COLUMNS
        exported = list(reader)
    assert summary["exported_count"] == 1
    assert exported[0]["queue_id"] == "queue_0001"
    assert exported[0]["expression"] == "rank(close)"
    assert exported[0]["proposed_decay"] == "5"
    assert exported[0]["variant_sharpe"] == ""
    assert exported[0]["variant_status"] == "pending_manual_entry"


def test_importer_fills_numeric_metrics_correctly(tmp_path):
    template = tmp_path / "template.jsonl"
    sheet = tmp_path / "entry.csv"
    _write_jsonl(template, [_template_row()])
    rows, _ = export_rows(template)
    rows[0].update(
        {
            "variant_sharpe": "0.9",
            "variant_fitness": "0.45",
            "variant_returns": "0.04",
            "variant_turnover": "0.18",
            "variant_drawdown": "0.03",
            "variant_margin": "0.001",
            "variant_long_count": "800",
            "variant_short_count": "790",
            "manual_notes": "manual fill",
        }
    )
    _write_csv(sheet, rows)

    output, summary = import_results(template_path=template, csv_path=sheet)

    assert summary["updated_count"] == 1
    assert output[0]["variant_sharpe"] == 0.9
    assert output[0]["variant_long_count"] == 800
    assert output[0]["variant_short_count"] == 790
    assert output[0]["variant_status"] == "completed"
    assert output[0]["manual_notes"] == "manual fill"


def test_blank_cells_remain_null_and_pending_rows_remain_pending(tmp_path):
    template = tmp_path / "template.jsonl"
    sheet = tmp_path / "entry.csv"
    _write_jsonl(template, [_template_row()])
    rows, _ = export_rows(template)
    rows[0]["variant_status"] = ""
    _write_csv(sheet, rows)

    output, _ = import_results(template_path=template, csv_path=sheet)

    assert output[0]["variant_sharpe"] is None
    assert output[0]["variant_fitness"] is None
    assert output[0]["variant_status"] == "pending_manual_entry"


def test_unmatched_queue_id_is_reported_safely(tmp_path):
    template = tmp_path / "template.jsonl"
    sheet = tmp_path / "entry.csv"
    _write_jsonl(template, [_template_row()])
    rows, _ = export_rows(template)
    rows[0]["queue_id"] = "missing_queue"
    rows[0]["variant_sharpe"] = "1.1"
    _write_csv(sheet, rows)

    output, summary = import_results(template_path=template, csv_path=sheet)

    assert summary["unmatched_csv_count"] == 1
    assert output[0]["variant_sharpe"] is None
    assert output[0]["variant_status"] == "pending_manual_entry"


def test_template_fields_are_preserved(tmp_path):
    template = tmp_path / "template.jsonl"
    sheet = tmp_path / "entry.csv"
    original = _template_row()
    _write_jsonl(template, [original])
    rows, _ = export_rows(template)
    rows[0]["variant_sharpe"] = "0.8"
    _write_csv(sheet, rows)

    output, _ = import_results(template_path=template, csv_path=sheet)

    for key, value in original.items():
        if key.startswith("variant_") or key == "manual_notes":
            continue
        assert output[0][key] == value


def test_variant_status_auto_completed_when_metrics_exist(tmp_path):
    template = tmp_path / "template.jsonl"
    sheet = tmp_path / "entry.csv"
    _write_jsonl(template, [_template_row()])
    rows, _ = export_rows(template)
    rows[0]["variant_sharpe"] = "0.8"
    rows[0]["variant_status"] = ""
    _write_csv(sheet, rows)

    output, _ = import_results(template_path=template, csv_path=sheet)

    assert output[0]["variant_status"] == "completed"


def test_valid_jsonl_output(tmp_path):
    out = tmp_path / "filled.jsonl"
    rows = [_template_row(variant_sharpe=0.8, variant_status="completed")]

    write_jsonl(out, rows)

    decoded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert decoded == rows
