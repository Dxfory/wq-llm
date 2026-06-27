import json
import subprocess
import sys
from pathlib import Path

from generation_two.tools.build_quantml_template_adapter import (
    QUANTML_HIGH_WIN_TEMPLATE_COUNT,
    build_quantml_template_adapter,
    matching_slots,
    render_markdown,
    write_json,
    write_jsonl,
    write_text,
)


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def _field(field_id, category="fundamental", field_type="MATRIX", alpha_count=10, coverage=0.8):
    return {
        "id": field_id,
        "description": f"{field_id} description",
        "category": {"id": category, "name": category.title()},
        "dataset": {"id": "fixture", "name": "Fixture"},
        "type": field_type,
        "coverage": coverage,
        "alphaCount": alpha_count,
    }


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_adapter_embeds_all_six_quantml_high_win_templates_and_never_auto_submits(tmp_path):
    fields = tmp_path / "fields.json"
    _write_json(
        fields,
        [
            _field("operating_income", alpha_count=90),
            _field("equity", alpha_count=80),
            _field("est_eps", category="analyst", alpha_count=70),
            _field("free_cash_flow_reported_value", alpha_count=60),
            _field("close", category="pv", alpha_count=100),
            _field("open", category="pv", alpha_count=95),
            _field("sales", alpha_count=50),
            _field("assets", alpha_count=40),
        ],
    )

    outputs = build_quantml_template_adapter(fields_path=fields, seed=42)

    assert len(outputs.prototypes) == QUANTML_HIGH_WIN_TEMPLATE_COUNT == 6
    assert {row["source_template_id"] for row in outputs.prototypes} == {
        "quantml_high_win_A",
        "quantml_high_win_B",
        "quantml_high_win_C",
        "quantml_high_win_D",
        "quantml_high_win_E",
        "quantml_high_win_F",
    }
    assert all(row["template_status"] == "reference_prototype" for row in outputs.prototypes)
    assert all(row["auto_submit_allowed"] is False for row in outputs.prototypes)
    assert all(row["auto_simulate_allowed"] is False for row in outputs.prototypes)
    assert outputs.summary["prototype_count"] == 6
    assert outputs.summary["sidecar_only"] is True


def test_adapter_indexes_every_external_field_and_builds_slot_candidates(tmp_path):
    fields = tmp_path / "fields.json"
    payload = [
        _field("operating_income", alpha_count=90),
        _field("ebit", alpha_count=80),
        _field("equity", alpha_count=75),
        _field("assets", alpha_count=70),
        _field("est_eps", category="analyst", alpha_count=65),
        _field("free_cash_flow_reported_value", alpha_count=60),
        _field("close", category="pv", alpha_count=100),
        _field("open", category="pv", alpha_count=95),
        _field("sales", alpha_count=55),
        _field("volume", category="pv", alpha_count=50),
    ]
    _write_json(fields, payload)

    outputs = build_quantml_template_adapter(fields_path=fields, seed=42)

    assert len(outputs.field_index) == len(payload)
    assert outputs.summary["external_field_count"] == len(payload)
    slot_names = {row["slot_name"] for row in outputs.field_mapping_candidates}
    assert {"PROFIT_FIELD", "EQUITY_FIELD", "ANALYST_EPS_FIELD", "FCF_FIELD", "SALES_FIELD", "ASSETS_FIELD"} <= slot_names
    assert any(row["field_id"] == "operating_income" and row["slot_name"] == "PROFIT_FIELD" for row in outputs.field_mapping_candidates)
    assert any(row["field_id"] == "est_eps" and row["slot_name"] == "ANALYST_EPS_FIELD" for row in outputs.field_mapping_candidates)


def test_adapter_adds_primitive_price_fields_when_source_cache_omits_them(tmp_path):
    fields = tmp_path / "fields.json"
    _write_json(
        fields,
        [
            _field("operating_income", alpha_count=90),
            _field("est_eps", category="analyst", alpha_count=70),
            _field("sales", alpha_count=50),
            _field("assets", alpha_count=40),
        ],
    )

    outputs = build_quantml_template_adapter(fields_path=fields, seed=42)

    indexed = {row["field_id"] for row in outputs.field_index}
    assert {"open", "close"} <= indexed
    slot_names = {row["slot_name"] for row in outputs.field_mapping_candidates}
    assert {"PRICE_OPEN_FIELD", "PRICE_CLOSE_FIELD"} <= slot_names
    assert outputs.summary["source_status"]["primitive_field_count"] >= 2


def test_adapter_generates_safe_project_candidates_from_compatible_templates(tmp_path):
    fields = tmp_path / "fields.json"
    _write_json(
        fields,
        [
            _field("operating_income", alpha_count=90),
            _field("equity", alpha_count=80),
            _field("est_eps", category="analyst", alpha_count=70),
            _field("free_cash_flow_reported_value", alpha_count=60),
            _field("close", category="pv", alpha_count=100),
            _field("open", category="pv", alpha_count=95),
            _field("sales", alpha_count=50),
            _field("assets", alpha_count=40),
        ],
    )

    outputs = build_quantml_template_adapter(fields_path=fields, max_candidates_per_template=2, seed=42)

    assert outputs.adapted_candidates
    expressions = [row["adapted_expression"] for row in outputs.adapted_candidates]
    assert any("rank(ts_rank(operating_income / equity, 126))" == expression for expression in expressions)
    assert all("group_rank" not in expression for expression in expressions)
    assert all(row["candidate_status"] == "planned_only" for row in outputs.adapted_candidates)
    assert all(row["manual_review_required"] is True for row in outputs.adapted_candidates)
    assert all(row["auto_submit_allowed"] is False for row in outputs.adapted_candidates)
    assert all(row["auto_simulate_allowed"] is False for row in outputs.adapted_candidates)


def test_adapter_blocks_or_reviews_templates_when_required_slots_are_missing(tmp_path):
    fields = tmp_path / "fields.json"
    _write_json(fields, [_field("close", category="pv"), _field("open", category="pv")])

    outputs = build_quantml_template_adapter(fields_path=fields, seed=42)

    assert outputs.adapted_candidates == []
    assert outputs.summary["adapted_candidate_count"] == 0
    assert outputs.summary["missing_slot_distribution"]["PROFIT_FIELD"] >= 1
    assert "No automatic simulation or submission was performed." in outputs.summary["risk_warnings"]


def test_price_slots_require_exact_open_and_close_fields():
    assert matching_slots("close") == ["PRICE_CLOSE_FIELD"]
    assert matching_slots("open") == ["PRICE_OPEN_FIELD"]
    assert "PRICE_CLOSE_FIELD" not in matching_slots("news_spy_close")
    assert "PRICE_OPEN_FIELD" not in matching_slots("opening_gap_percent")


def test_writers_emit_json_jsonl_and_markdown(tmp_path):
    fields = tmp_path / "fields.json"
    _write_json(fields, [_field("operating_income"), _field("equity")])
    outputs = build_quantml_template_adapter(fields_path=fields, seed=42)
    report_out = tmp_path / "report.json"
    proto_out = tmp_path / "prototypes.jsonl"
    summary_out = tmp_path / "summary.md"

    write_json(report_out, outputs.summary)
    write_jsonl(proto_out, outputs.prototypes)
    write_text(summary_out, render_markdown(outputs.summary))

    assert json.loads(report_out.read_text(encoding="utf-8"))["adapter_version"] == "quantml_template_adapter_v1"
    assert len(_read_jsonl(proto_out)) == 6
    assert "# QuantML Template Adapter Report" in summary_out.read_text(encoding="utf-8")


def test_cli_writes_all_sidecar_outputs(tmp_path):
    fields = tmp_path / "fields.json"
    _write_json(fields, [_field("operating_income"), _field("equity"), _field("close", category="pv"), _field("open", category="pv")])
    prototypes = tmp_path / "prototypes.jsonl"
    field_index = tmp_path / "field_index.jsonl"
    mappings = tmp_path / "mappings.jsonl"
    candidates = tmp_path / "candidates.jsonl"
    report = tmp_path / "report.json"
    summary = tmp_path / "summary.md"

    completed = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/build_quantml_template_adapter.py",
            "--fields",
            str(fields),
            "--prototypes-out",
            str(prototypes),
            "--field-index-out",
            str(field_index),
            "--field-mapping-out",
            str(mappings),
            "--candidates-out",
            str(candidates),
            "--report-out",
            str(report),
            "--summary-out",
            str(summary),
            "--seed",
            "42",
        ],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        capture_output=True,
        check=True,
    )

    assert "QuantML template adapter written" in completed.stdout
    assert len(_read_jsonl(prototypes)) == 6
    assert len(_read_jsonl(field_index)) == 4
    assert report.exists()
    assert summary.exists()
