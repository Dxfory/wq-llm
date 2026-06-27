import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

from run_template_lab_full_system_dry_run import run_template_lab_full_system_dry_run  # noqa: E402
from template_lab_field_family import (  # noqa: E402
    build_template_lab_field_family_index,
    classify_expression,
    classify_field,
    extract_field_tokens,
    write_field_family_outputs,
)
from template_lab_research_state import build_template_lab_research_state  # noqa: E402


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return path


def _write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_field_classifier_core_families():
    assert classify_field("anl10_cpsfy2_smart_ests_v2_2359")["family"] == "analyst_estimate"
    assert classify_field("close")["family"] == "price_volume"
    assert classify_field("volume")["family"] == "price_volume"
    assert classify_field("free_cashflow")["family"] == "cashflow"
    assert classify_field("mdl_alpha_score")["family"] == "model_signal"
    assert classify_field("strange_private_field")["family"] == "unknown_or_other"


def test_expression_parser_extracts_fields_and_ignores_operators():
    fields = extract_field_tokens("rank(ts_zscore(anl10_cpsfy2_smart_ests_v2_2359,40)) + ts_rank(close, 20)")

    assert fields == ["anl10_cpsfy2_smart_ests_v2_2359", "close"]
    assert "rank" not in fields
    assert "ts_zscore" not in fields


def test_concentration_score_increases_for_same_family_repetition():
    mixed = classify_expression("add(rank(close), rank(anl10_cpsfy2_smart_ests_v2_2359))")
    concentrated = classify_expression("add(rank(close), ts_rank(volume,20))")

    assert concentrated["concentration_score"] > mixed["concentration_score"]


def _fixture(tmp_path: Path) -> dict[str, Path]:
    memory = tmp_path / "memory"
    paths = {
        "global_results": memory / "global.csv",
        "field_leaderboard": memory / "field.csv",
        "template_leaderboard": memory / "template.csv",
        "transform_leaderboard": memory / "transform.csv",
        "llm_context": memory / "llm_context.json",
        "llm_recommendations": memory / "llm_recommendations.json",
        "evolution_state": memory / "evolution.json",
        "dedup_state": memory / "dedup.json",
        "next_batch_state": memory / "next_state.json",
        "research_state": memory / "research.json",
        "trusted_index": memory / "trusted.json",
        "collision_quarantine": memory / "quarantine.json",
        "provenance_audit": memory / "provenance.jsonl",
        "deduped_candidates": memory / "deduped.jsonl",
        "next_batch_queue": memory / "template_lab_next_batch_queue_next_batch_0001.jsonl",
        "next_batch_chunks": memory / "chunks" / "chunk.jsonl",
    }
    _write_csv(
        paths["global_results"],
        [
            {"queue_id": "q1", "candidate_id": "c1", "template_id": "t1", "expression": "rank(anl10_cpsfy2_smart_ests_v2_2359)", "simulation_status": "simulation_succeeded", "sharpe": "0.7", "fitness": "0.3"},
            {"queue_id": "q2", "candidate_id": "c2", "template_id": "t2", "expression": "rank(close)", "gate_decision": "quality_reject", "sharpe": "-0.4", "fitness": "-0.2"},
            {"queue_id": "q3", "candidate_id": "c3", "template_id": "t3", "expression": "rank(free_cashflow)", "simulation_status": "simulation_succeeded", "sharpe": "0.5", "fitness": "0.2"},
        ],
    )
    _write_csv(paths["field_leaderboard"], [{"field_family": "analyst_estimate"}])
    _write_csv(paths["template_leaderboard"], [{"template_id": "t1"}])
    _write_csv(paths["transform_leaderboard"], [{"transform": "rank"}])
    _write_json(paths["llm_context"], {})
    _write_json(paths["llm_recommendations"], {"metadata": {"source": "manual_llm_response"}, "recommendations": {"candidate_template_ideas": [{"candidate_id": "idea", "expression": "rank(mdl_alpha_score)"}]}})
    _write_json(paths["evolution_state"], {})
    _write_json(paths["dedup_state"], {})
    _write_json(paths["next_batch_state"], {})
    _write_json(paths["research_state"], {})
    _write_json(paths["trusted_index"], {"untrusted_queue_ids": []})
    _write_json(paths["collision_quarantine"], {"contaminated_queue_ids": []})
    _write_jsonl(paths["provenance_audit"], [])
    _write_jsonl(paths["deduped_candidates"], [{"candidate_id": "d1", "expression": "rank(total_debt)"}])
    _write_jsonl(paths["next_batch_queue"], [{"queue_id": "nb1", "expression": "rank(close)"}])
    _write_jsonl(paths["next_batch_chunks"], [{"queue_id": "nb2", "expression": "rank(revenue_growth)"}])
    return paths


def test_family_summary_aggregates_success_and_reject_evidence(tmp_path):
    paths = _fixture(tmp_path)

    result = build_template_lab_field_family_index(
        global_results=paths["global_results"],
        field_leaderboard=paths["field_leaderboard"],
        template_leaderboard=paths["template_leaderboard"],
        transform_leaderboard=paths["transform_leaderboard"],
        llm_context=paths["llm_context"],
        llm_recommendations=paths["llm_recommendations"],
        evolution_state=paths["evolution_state"],
        dedup_state=paths["dedup_state"],
        next_batch_state=paths["next_batch_state"],
        research_state=paths["research_state"],
        trusted_index=paths["trusted_index"],
        collision_quarantine=paths["collision_quarantine"],
        provenance_audit=paths["provenance_audit"],
        deduped_candidates=paths["deduped_candidates"],
        next_batch_queue_glob=str(paths["next_batch_queue"]),
        next_batch_chunks_glob=str(paths["next_batch_chunks"]),
    )

    families = {row["family"]: row for row in result["index"]["families"]}
    assert families["analyst_estimate"]["trusted_success_count"] == 1
    assert families["price_volume"]["quality_reject_count"] == 1
    assert "analyst_estimate" in result["summary"]["families_with_positive_evidence"]
    assert "price_volume" in result["summary"]["families_with_negative_evidence"]


def test_outputs_have_required_sections_and_missing_inputs_do_not_crash(tmp_path):
    result = build_template_lab_field_family_index(
        global_results=tmp_path / "missing.csv",
        field_leaderboard=tmp_path / "missing_field.csv",
        template_leaderboard=tmp_path / "missing_template.csv",
        transform_leaderboard=tmp_path / "missing_transform.csv",
        llm_context=tmp_path / "missing_context.json",
        llm_recommendations=tmp_path / "missing_recs.json",
        evolution_state=tmp_path / "missing_evolution.json",
        dedup_state=tmp_path / "missing_dedup.json",
        next_batch_state=tmp_path / "missing_next.json",
        research_state=tmp_path / "missing_research.json",
        trusted_index=tmp_path / "missing_trusted.json",
        collision_quarantine=tmp_path / "missing_quarantine.json",
        provenance_audit=tmp_path / "missing_provenance.jsonl",
        deduped_candidates=tmp_path / "missing_deduped.jsonl",
        next_batch_queue_glob=str(tmp_path / "none*.jsonl"),
        next_batch_chunks_glob=str(tmp_path / "chunks" / "**" / "*.jsonl"),
    )
    outputs = write_field_family_outputs(
        result,
        out_index=tmp_path / "index.json",
        out_audit=tmp_path / "audit.jsonl",
        out_summary=tmp_path / "summary.json",
        out_report=tmp_path / "report.md",
    )

    assert result["index"]["schema_version"] == "p13_v1"
    assert "families" in result["index"]
    assert "candidate_classifications" in result["index"]
    assert result["summary"]["missing_inputs"]
    assert Path(outputs["report"]).exists()


def test_p12_research_state_includes_p13_field_family_summary(tmp_path):
    paths = _fixture(tmp_path)
    result = build_template_lab_field_family_index(
        global_results=paths["global_results"],
        field_leaderboard=paths["field_leaderboard"],
        template_leaderboard=paths["template_leaderboard"],
        transform_leaderboard=paths["transform_leaderboard"],
        llm_context=paths["llm_context"],
        llm_recommendations=paths["llm_recommendations"],
        evolution_state=paths["evolution_state"],
        dedup_state=paths["dedup_state"],
        next_batch_state=paths["next_batch_state"],
        research_state=paths["research_state"],
        trusted_index=paths["trusted_index"],
        collision_quarantine=paths["collision_quarantine"],
        provenance_audit=paths["provenance_audit"],
        deduped_candidates=paths["deduped_candidates"],
        next_batch_queue_glob=str(paths["next_batch_queue"]),
        next_batch_chunks_glob=str(paths["next_batch_chunks"]),
    )
    summary_path = tmp_path / "field_family_summary.json"
    index_path = tmp_path / "field_family_index.json"
    write_field_family_outputs(result, out_index=index_path, out_audit=tmp_path / "audit.jsonl", out_summary=summary_path, out_report=tmp_path / "report.md")
    research_paths = {
        "field_family_summary": summary_path,
        "field_family_index": index_path,
        "runtime_mode": tmp_path / "missing_runtime.json",
    }

    state = build_template_lab_research_state(paths=research_paths)

    assert state["factor_family_summary"]["families_detected"] == result["summary"]["families_detected"]
    assert state["factor_family_summary"]["recommended_family_actions"]


def test_full_system_dry_run_includes_p13_step(tmp_path):
    calls: list[str] = []

    def fake_runner(command, *, cwd):
        joined = " ".join(command)
        calls.append(joined)
        assert "execute-submit" not in joined
        assert "execute-poll" not in joined
        assert "execute-llm" not in joined
        return {"returncode": 0, "stdout": "", "stderr": ""}

    result = run_template_lab_full_system_dry_run(
        runtime_mode_path=tmp_path / "runtime.json",
        manual_response_file=tmp_path / "missing.json",
        registry_path=tmp_path / "registry.json",
        out_state=tmp_path / "state.json",
        out_report=tmp_path / "report.md",
        runner=fake_runner,
    )

    assert result["dry_run_completed"] is True
    assert any("build_template_lab_field_family_index.py" in call for call in calls)
    assert result["live_api_called"] is False
    assert result["simulation_submit_poll_called"] is False
    assert result["submit_alpha_called"] is False
