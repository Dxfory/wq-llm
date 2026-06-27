from __future__ import annotations

import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

import build_template_lab_next_batch as next_batch_cli
from template_lab_result_provenance import expression_hash
from template_lab_next_batch_selector import (
    build_template_lab_next_batch,
    write_template_lab_next_batch_outputs,
)


def _paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "deduped_candidates": tmp_path / "memory" / "template_lab_deduped_candidates.jsonl",
        "factor_family_index": tmp_path / "memory" / "template_lab_factor_family_index.json",
        "dedup_state": tmp_path / "memory" / "template_lab_dedup_state.json",
        "global_results": tmp_path / "memory" / "template_lab_global_results.csv",
        "dashboard_json": tmp_path / "memory" / "template_lab_mining_dashboard.json",
        "template_leaderboard": tmp_path / "memory" / "template_lab_template_leaderboard.csv",
        "field_leaderboard": tmp_path / "memory" / "template_lab_field_leaderboard.csv",
        "transform_leaderboard": tmp_path / "memory" / "template_lab_transform_leaderboard.csv",
        "llm_recommendations": tmp_path / "memory" / "template_lab_llm_recommendations.json",
        "llm_context": tmp_path / "memory" / "template_lab_llm_context.json",
        "balanced_queue": tmp_path / "memory" / "template_lab_balanced_queue.jsonl",
        "simulation_state": tmp_path / "memory" / "template_lab_simulation_state.jsonl",
        "simulation_results_dir": tmp_path / "memory" / "template_lab_simulation_results",
        "next_batch_state": tmp_path / "memory" / "template_lab_next_batch_state.json",
        "next_batch_chunks_dir": tmp_path / "memory" / "template_lab_next_batch_chunks",
        "registry_path": tmp_path / "memory" / "template_lab_next_batch_registry.json",
    }


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _candidate(candidate_id: str, expression: str, **overrides) -> dict:
    row = {
        "candidate_id": candidate_id,
        "template_id": "tpl_a",
        "parent_template_id": "tpl_parent_a",
        "expression": expression,
        "expression_normalized": expression,
        "expression_hash": candidate_id,
        "factor_family_id": f"family_{candidate_id}",
        "field_list": ["close"],
        "fields": ["close"],
        "field_family_signature": "price",
        "field_signature": "close",
        "transform_list": ["rank", "ts_zscore"],
        "operators": ["rank", "ts_zscore"],
        "transform_signature": "rank>ts_zscore",
        "window_list": ["20"],
        "windows": ["20"],
        "p10_score": 50.0,
        "priority": 5,
        "confidence": "medium",
        "p10_risk_flags": [],
        "risk_flags": [],
        "dedup_status": "keep",
        "ready_for_p9": True,
        "safe_to_simulate": True,
        "provenance": {"created_by": "P8B"},
    }
    row.update(overrides)
    return row


def _write_fixture(tmp_path: Path, candidates: list[dict]) -> dict[str, Path]:
    paths = _paths(tmp_path)
    _write_jsonl(paths["deduped_candidates"], candidates)
    families = [
        {
            "family_id": row.get("factor_family_id"),
            "field_family": row.get("field_family_signature"),
            "recommendation": "cautious_explore" if row.get("dedup_status") == "weak_family_keep_cautious" else "explore",
        }
        for row in candidates
    ]
    _write_json(paths["factor_family_index"], {"families": families})
    _write_json(paths["dedup_state"], {"kept_candidates": len(candidates)})
    _write_json(paths["dashboard_json"], {"executive_summary": {"best_sharpe": 0.54}})
    _write_json(paths["llm_recommendations"], {"metadata": {"source": "manual_response"}})
    _write_json(paths["llm_context"], {"metadata": {}})
    _write_jsonl(paths["balanced_queue"], [{"queue_id": "old", "expression": "rank(ts_delta(volume,5))"}])
    _write_jsonl(paths["simulation_state"], [])
    paths["simulation_results_dir"].mkdir(parents=True, exist_ok=True)
    _write_jsonl(paths["simulation_results_dir"] / "template_lab_results.jsonl", [])
    _write_csv(
        paths["global_results"],
        [{"queue_id": "old_success", "expression": "rank(ts_zscore(open,20))", "simulation_status": "simulation_succeeded", "alpha_id": "abc"}],
        ["queue_id", "expression", "simulation_status", "alpha_id"],
    )
    _write_csv(
        paths["template_leaderboard"],
        [{"template_id": "tpl_parent_weak", "mean_sharpe": "-0.2", "recommendation": "cool_down"}],
        ["template_id", "mean_sharpe", "recommendation"],
    )
    _write_csv(
        paths["field_leaderboard"],
        [{"kind": "field", "name": "close", "mean_sharpe": "0.1", "recommendation": "keep_testing"}],
        ["kind", "name", "mean_sharpe", "recommendation"],
    )
    _write_csv(
        paths["transform_leaderboard"],
        [{"kind": "transform", "name": "ts_zscore", "mean_sharpe": "0.1", "recommendation": "keep_testing"}],
        ["kind", "name", "mean_sharpe", "recommendation"],
    )
    return paths


def _build(tmp_path: Path, candidates: list[dict], **overrides):
    paths = _write_fixture(tmp_path, candidates)
    kwargs = {**paths, "generated_at": "2026-01-01T00:00:00+00:00", "target_size": 20, "chunk_size": 2}
    kwargs.update(overrides)
    return build_template_lab_next_batch(**kwargs)


def test_loads_deduped_p10_candidates_and_selects_eligible_rows(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])

    assert result["state"]["eligible_candidates"] == 1
    assert result["state"]["selected_candidates"] == 1


def test_excludes_safe_to_simulate_false(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))", safe_to_simulate=False)])

    assert result["state"]["eligible_candidates"] == 0
    assert result["audit_rows"][0]["exclude_reason"] == "not_safe_to_simulate"


def test_excludes_ready_for_p9_false(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))", ready_for_p9=False)])

    assert result["state"]["eligible_candidates"] == 0
    assert result["audit_rows"][0]["exclude_reason"] == "not_ready_for_p9"


def test_excludes_duplicate_expressions_already_simulated(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(open,20))")])

    assert result["state"]["eligible_candidates"] == 0
    assert result["audit_rows"][0]["exclude_reason"] == "already_simulated_success"


def test_contaminated_expression_hash_is_not_used_for_duplicate_exclusion(tmp_path):
    paths = _write_fixture(tmp_path, [_candidate("a", "rank(ts_zscore(open,20))")])
    trusted_index = paths["registry_path"].with_name("template_lab_trusted_result_index.json")
    expr_hash = expression_hash("rank(ts_zscore(open,20))")
    trusted_index.write_text(
        json.dumps(
            {
                "schema_version": "p9d_v1",
                "provenance_audit_loaded": True,
                "trusted_queue_ids": [],
                "trusted_expression_hashes": [],
                "trusted_alpha_ids": [],
                "untrusted_queue_ids": ["old_success"],
                "untrusted_expression_hashes": [expr_hash],
                "trusted_for_duplicate_exclusion": [],
                "excluded_from_duplicate_exclusion": [expr_hash],
            }
        ),
        encoding="utf-8",
    )

    result = build_template_lab_next_batch(
        **paths,
        trusted_result_index=trusted_index,
        generated_at="2026-01-01T00:00:00+00:00",
    )

    assert result["state"]["eligible_candidates"] == 1
    assert result["queue_rows"][0]["queue_id"] == "template_lab_next_batch_0001_000001"


def test_trusted_expression_hash_is_still_used_for_duplicate_exclusion(tmp_path):
    paths = _write_fixture(tmp_path, [_candidate("a", "rank(ts_zscore(open,20))")])
    trusted_index = paths["registry_path"].with_name("template_lab_trusted_result_index.json")
    expr_hash = expression_hash("rank(ts_zscore(open,20))")
    trusted_index.write_text(
        json.dumps(
            {
                "schema_version": "p9d_v1",
                "provenance_audit_loaded": True,
                "trusted_queue_ids": ["old_success"],
                "trusted_expression_hashes": [expr_hash],
                "trusted_alpha_ids": ["abc"],
                "untrusted_queue_ids": [],
                "untrusted_expression_hashes": [],
                "trusted_for_duplicate_exclusion": [expr_hash],
                "excluded_from_duplicate_exclusion": [],
            }
        ),
        encoding="utf-8",
    )

    result = build_template_lab_next_batch(
        **paths,
        trusted_result_index=trusted_index,
        generated_at="2026-01-01T00:00:00+00:00",
    )

    assert result["state"]["eligible_candidates"] == 0
    assert result["audit_rows"][0]["exclude_reason"] == "already_simulated_success"


def test_ranks_by_p10_score_priority_confidence(tmp_path):
    result = _build(
        tmp_path,
        [
            _candidate("low", "rank(ts_zscore(close,20))", p10_score=10, priority=9, confidence="low"),
            _candidate("high", "rank(ts_rank(returns,60))", p10_score=80, priority=1, confidence="high", fields=["returns"], field_family_signature="returns", transform_signature="rank>ts_rank"),
        ],
    )

    assert result["queue_rows"][0]["candidate_id"] == "high"


def test_applies_max_per_template_cap(tmp_path):
    candidates = [_candidate(f"c{i}", f"rank(ts_zscore(close,{20 + i}))", template_id="same_tpl") for i in range(4)]
    result = _build(tmp_path, candidates, max_per_template=2)

    assert result["state"]["selected_candidates"] == 2
    assert any(row["exclude_reason"] == "template_cap_exceeded" for row in result["audit_rows"])


def test_applies_max_per_field_family_cap(tmp_path):
    candidates = [_candidate(f"c{i}", f"rank(ts_zscore(close,{20 + i}))", template_id=f"tpl{i}") for i in range(4)]
    result = _build(tmp_path, candidates, max_per_field_family=2)

    assert result["state"]["selected_candidates"] == 2
    assert any(row["exclude_reason"] == "field_family_cap_exceeded" for row in result["audit_rows"])


def test_applies_max_per_transform_signature_cap(tmp_path):
    candidates = [
        _candidate(f"c{i}", f"rank(ts_zscore(field{i},{20 + i}))", template_id=f"tpl{i}", fields=[f"field{i}"], field_signature=f"field{i}", field_family_signature=f"fam{i}")
        for i in range(4)
    ]
    result = _build(tmp_path, candidates, max_per_transform_signature=2)

    assert result["state"]["selected_candidates"] == 2
    assert any(row["exclude_reason"] == "transform_cap_exceeded" for row in result["audit_rows"])


def test_writes_queue_file_with_required_fields(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    outputs = write_template_lab_next_batch_outputs(
        result,
        out_queue=tmp_path / "memory" / "queue.jsonl",
        out_chunks_dir=tmp_path / "memory" / "chunks",
        out_state=tmp_path / "memory" / "state.json",
        out_report=tmp_path / "reports" / "report.md",
        out_manifest=tmp_path / "memory" / "manifest.json",
        out_audit=tmp_path / "memory" / "audit.jsonl",
        registry_path=tmp_path / "memory" / "registry.json",
    )
    row = json.loads(Path(outputs["queue"]).read_text(encoding="utf-8").splitlines()[0])

    assert row["queue_id"] == "template_lab_next_batch_0001_000001"
    assert row["source"] == "p9_next_batch"
    assert row["submit_alpha_allowed"] is False
    assert row["auto_simulate_allowed"] is True


def test_writes_chunk_files_with_correct_chunk_size(tmp_path):
    candidates = [_candidate(f"c{i}", f"rank(ts_zscore(field{i},20))", fields=[f"field{i}"], field_signature=f"field{i}", field_family_signature=f"fam{i}", template_id=f"tpl{i}") for i in range(3)]
    result = _build(tmp_path, candidates, chunk_size=2)
    outputs = write_template_lab_next_batch_outputs(
        result,
        out_queue=tmp_path / "memory" / "queue.jsonl",
        out_chunks_dir=tmp_path / "memory" / "chunks",
        out_state=tmp_path / "memory" / "state.json",
        out_report=tmp_path / "reports" / "report.md",
        out_manifest=tmp_path / "memory" / "manifest.json",
        out_audit=tmp_path / "memory" / "audit.jsonl",
        registry_path=tmp_path / "memory" / "registry.json",
    )

    assert len(outputs["chunk_paths"]) == 2
    assert len(Path(outputs["chunk_paths"][0]).read_text(encoding="utf-8").splitlines()) == 2


def test_writes_state_json_and_report_md(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    outputs = write_template_lab_next_batch_outputs(
        result,
        out_queue=tmp_path / "memory" / "queue.jsonl",
        out_chunks_dir=tmp_path / "memory" / "chunks",
        out_state=tmp_path / "memory" / "state.json",
        out_report=tmp_path / "reports" / "report.md",
        out_manifest=tmp_path / "memory" / "manifest.json",
        out_audit=tmp_path / "memory" / "audit.jsonl",
        registry_path=tmp_path / "memory" / "registry.json",
    )

    assert Path(outputs["state"]).exists()
    assert "Template Lab Next Batch Report" in Path(outputs["report"]).read_text(encoding="utf-8")


def test_produces_next_recommended_batch_cycle_commands(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])

    assert "run_template_lab_batch_cycle.py" in result["state"]["next_recommended_command"]
    assert "--execute-submit" in result["state"]["next_recommended_command"]


def test_handles_limited_candidate_supply_gracefully(tmp_path):
    result = _build(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")], target_size=20)

    assert result["state"]["selected_candidates"] == 1
    assert result["state"]["target_size"] == 20


def test_does_not_modify_p6_balanced_behavior():
    source = (ROOT / "generation_two" / "core" / "template_lab_auto_loop.py").read_text(encoding="utf-8")

    assert "template_lab_balanced_chunks" in source
    assert "template_lab_next_batch_chunks" not in source


def test_no_llm_api_worldquant_submit_poll_imports_or_calls_are_used():
    source = (ROOT / "generation_two" / "core" / "template_lab_next_batch_selector.py").read_text(encoding="utf-8").lower()
    banned = [
        "import requests",
        "from requests",
        "import worldquant",
        "from worldquant",
        "submit_alpha(",
        "submit_alpha_client",
        "poll_simulation(",
        "brain_client",
        "openai",
    ]

    assert not any(token in source for token in banned)


def test_cli_writes_all_required_outputs(tmp_path):
    paths = _write_fixture(tmp_path, [_candidate("a", "rank(ts_zscore(close,20))")])
    out_queue = tmp_path / "memory" / "queue.jsonl"
    out_chunks = tmp_path / "memory" / "chunks"
    out_state = tmp_path / "memory" / "state.json"
    out_report = tmp_path / "reports" / "report.md"
    out_manifest = tmp_path / "memory" / "manifest.json"
    out_audit = tmp_path / "memory" / "audit.jsonl"
    rc = next_batch_cli.main(
        [
            "--deduped-candidates",
            str(paths["deduped_candidates"]),
            "--factor-family-index",
            str(paths["factor_family_index"]),
            "--dedup-state",
            str(paths["dedup_state"]),
            "--global-results",
            str(paths["global_results"]),
            "--dashboard-json",
            str(paths["dashboard_json"]),
            "--template-leaderboard",
            str(paths["template_leaderboard"]),
            "--field-leaderboard",
            str(paths["field_leaderboard"]),
            "--transform-leaderboard",
            str(paths["transform_leaderboard"]),
            "--llm-recommendations",
            str(paths["llm_recommendations"]),
            "--llm-context",
            str(paths["llm_context"]),
            "--balanced-queue",
            str(paths["balanced_queue"]),
            "--simulation-state",
            str(paths["simulation_state"]),
            "--simulation-results-dir",
            str(paths["simulation_results_dir"]),
            "--registry-path",
            str(paths["registry_path"]),
            "--out-queue",
            str(out_queue),
            "--out-chunks-dir",
            str(out_chunks),
            "--out-state",
            str(out_state),
            "--out-report",
            str(out_report),
            "--out-manifest",
            str(out_manifest),
            "--out-audit",
            str(out_audit),
            "--chunk-size",
            "1",
        ]
    )

    assert rc == 0
    assert out_queue.exists()
    assert (out_chunks / "next_batch_0001" / "template_lab_next_batch_chunk_0001.jsonl").exists()
    assert out_state.exists()
    assert out_report.exists()
    assert out_manifest.exists()
    assert out_audit.exists()
