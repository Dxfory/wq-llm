import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

from run_template_lab_batch_cycle import run_template_lab_batch_cycle  # noqa: E402
from run_template_lab_simulation_stateful import run_template_lab_simulation_stateful  # noqa: E402
from template_lab_result_provenance import expression_hash  # noqa: E402


NOW = "2026-05-26T00:00:00+00:00"


def _policy() -> dict:
    return {
        "policy_status": "controlled_simulation",
        "auto_submit_allowed": False,
        "max_concurrent_simulations": 2,
        "max_batch_size": 10,
        "stop_on_rate_limit": True,
    }


def _queue_row(
    queue_id: str = "template_lab_next_batch_0010_000001",
    *,
    candidate_id: str = "llm_idea_guard_001",
    expression: str = "rank(ts_zscore(anl10_cpsfy2_smart_ests_v2_2359,40))",
) -> dict:
    return {
        "queue_id": queue_id,
        "candidate_id": candidate_id,
        "template_id": "evolved_manual_llm_idea_001",
        "expression": expression,
        "settings": {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SECTOR",
            "decay": 4,
            "truncation": 0.08,
            "pasteurization": "On",
            "language": "Fast Expression",
            "instrument_type": "Equity",
        },
        "auto_submit_allowed": False,
        "submitted_alpha": False,
    }


def _success_result(row: dict, *, queue_id: str | None = None, alpha_id: str = "alpha_existing") -> dict:
    return {
        **row,
        "queue_id": queue_id or row["queue_id"],
        "simulation_status": "simulation_succeeded",
        "alpha_id": alpha_id,
        "simulation_url": f"https://progress.test/{queue_id or row['queue_id']}",
        "sharpe": 0.5,
        "fitness": 0.2,
        "returns": 0.03,
        "turnover": 0.2,
        "drawdown": 0.04,
        "margin": 0.001,
        "long_count": 100,
        "short_count": 100,
        "raw_result_summary": {"success": True},
        "auto_submit_allowed": False,
        "submitted_alpha": False,
    }


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return path


def _fixture(tmp_path: Path, rows: list[dict], results: list[dict], trusted: dict | None = None, quarantine: dict | None = None) -> dict[str, Path]:
    paths = {
        "queue": tmp_path / "queue.jsonl",
        "policy": tmp_path / "policy.json",
        "results": tmp_path / "template_lab_existing.jsonl",
        "trusted": tmp_path / "trusted.json",
        "quarantine": tmp_path / "quarantine.json",
    }
    _write_jsonl(paths["queue"], rows)
    _write_json(paths["policy"], _policy())
    _write_jsonl(paths["results"], results)
    if trusted is not None:
        _write_json(paths["trusted"], trusted)
    if quarantine is not None:
        _write_json(paths["quarantine"], quarantine)
    return paths


def _run(paths: dict[str, Path], **overrides):
    kwargs = {
        "queue_path": paths["queue"],
        "policy_path": paths["policy"],
        "existing_results_glob": paths["results"],
        "execute": False,
        "submit_only": True,
        "max_submit": 2,
        "trusted_result_index": paths.get("trusted"),
        "collision_quarantine": paths.get("quarantine"),
        "now_utc": NOW,
    }
    kwargs.update(overrides)
    return run_template_lab_simulation_stateful(**kwargs)


def _trusted_index(*, trusted_hashes=(), untrusted_hashes=(), excluded_hashes=()) -> dict:
    return {
        "schema_version": "p9d_v1",
        "provenance_audit_loaded": True,
        "trusted_expression_hashes": list(trusted_hashes),
        "trusted_for_duplicate_exclusion": list(trusted_hashes),
        "untrusted_expression_hashes": list(untrusted_hashes),
        "excluded_from_duplicate_exclusion": list(excluded_hashes),
    }


def _quarantine(*, queue_ids=(), expression_hashes=(), rows=()) -> dict:
    return {
        "schema_version": "p9d_v1",
        "contaminated_queue_ids": list(queue_ids),
        "contaminated_expression_hashes": list(expression_hashes),
        "contaminated_result_rows": list(rows),
    }


def test_trusted_expression_hash_allows_existing_success_skip(tmp_path):
    row = _queue_row()
    expr_hash = expression_hash(row["expression"])
    paths = _fixture(
        tmp_path,
        [row],
        [_success_result(row)],
        trusted=_trusted_index(trusted_hashes=[expr_hash]),
        quarantine=_quarantine(),
    )

    run = _run(paths)

    assert run.summary["trusted_result_index_loaded"] is True
    assert run.summary["existing_success_trusted_skips"] == 1
    assert run.summary["skipped_existing_successes"] == 1
    assert run.summary["planned_submit_queue_ids"] == []


def test_untrusted_expression_hash_blocks_existing_success_skip(tmp_path):
    row = _queue_row()
    expr_hash = expression_hash(row["expression"])
    paths = _fixture(
        tmp_path,
        [row],
        [_success_result(row)],
        trusted=_trusted_index(untrusted_hashes=[expr_hash]),
        quarantine=_quarantine(),
    )

    run = _run(paths)

    assert run.summary["existing_success_untrusted_blocked_skips"] == 1
    assert run.summary["skipped_existing_successes"] == 0
    assert run.summary["planned_submit_queue_ids"] == [row["queue_id"]]


def test_contaminated_queue_id_blocks_existing_success_skip(tmp_path):
    row = _queue_row(candidate_id="llm_idea_collision")
    legacy = _success_result(row, queue_id="template_lab_next_batch_000001")
    expr_hash = expression_hash(row["expression"])
    paths = _fixture(
        tmp_path,
        [row],
        [legacy],
        trusted=_trusted_index(trusted_hashes=[expr_hash]),
        quarantine=_quarantine(queue_ids=["template_lab_next_batch_000001"]),
    )

    run = _run(paths)

    assert run.summary["existing_success_quarantine_blocked_skips"] == 1
    assert run.summary["planned_submit_queue_ids"] == [row["queue_id"]]


def test_quarantined_row_blocks_existing_success_skip(tmp_path):
    row = _queue_row(candidate_id="llm_idea_quarantined")
    legacy = _success_result(row, queue_id="template_lab_next_batch_000002", alpha_id="alpha_quarantined")
    expr_hash = expression_hash(row["expression"])
    paths = _fixture(
        tmp_path,
        [row],
        [legacy],
        trusted=_trusted_index(trusted_hashes=[expr_hash]),
        quarantine=_quarantine(rows=[{"candidate_id": row["candidate_id"], "alpha_id": "alpha_quarantined"}]),
    )

    run = _run(paths)

    assert run.summary["existing_success_quarantine_blocked_skips"] == 1
    assert run.summary["planned_submit_queue_ids"] == [row["queue_id"]]


def test_versioned_queue_id_does_not_collide_with_legacy_queue_id(tmp_path):
    row = _queue_row(queue_id="template_lab_next_batch_0010_000001", candidate_id="new_candidate")
    legacy_row = _queue_row(queue_id="template_lab_next_batch_000001", candidate_id="old_candidate", expression=row["expression"])
    paths = _fixture(
        tmp_path,
        [row],
        [_success_result(legacy_row)],
        trusted=_trusted_index(trusted_hashes=[expression_hash(row["expression"])]),
        quarantine=_quarantine(),
    )

    run = _run(paths)

    assert run.summary["existing_success_candidates_considered"] == 0
    assert run.summary["planned_submit_queue_ids"] == [row["queue_id"]]


def test_missing_provenance_files_preserve_legacy_existing_success_skip(tmp_path):
    row = _queue_row()
    paths = _fixture(tmp_path, [row], [_success_result(row)])
    missing_trusted = tmp_path / "missing_trusted.json"
    missing_quarantine = tmp_path / "missing_quarantine.json"

    run = _run(paths, trusted_result_index=missing_trusted, collision_quarantine=missing_quarantine)

    assert run.summary["trusted_result_index_loaded"] is False
    assert run.summary["collision_quarantine_loaded"] is False
    assert run.summary["existing_success_trusted_skips"] == 1
    assert run.summary["skipped_existing_successes"] == 1


def test_next_batch_0010_contaminated_historical_alpha_ids_are_planned_for_submit(tmp_path):
    rows = [
        _queue_row("template_lab_next_batch_0010_000001", candidate_id="llm_idea_6e5744a3d781"),
        _queue_row("template_lab_next_batch_0010_000002", candidate_id="llm_idea_48d2d84840d3", expression="ts_rank(rank(anl10_cpsfy2_smart_ests_v2_2359),40)"),
        _queue_row("template_lab_next_batch_0010_000003", candidate_id="llm_idea_0b9335d81492", expression="rank(ts_rank(anl10_cpsnormal_increase_fy1,20))"),
    ]
    results = [
        _success_result(rows[0], queue_id="template_lab_next_batch_000001", alpha_id="6Xzqdp7J"),
        _success_result(rows[1], queue_id="template_lab_next_batch_000002", alpha_id="Wj9XOAnZ"),
        _success_result(rows[2], queue_id="template_lab_next_batch_000001", alpha_id="6Xzqdp7J"),
    ]
    hashes = [expression_hash(row["expression"]) for row in rows]
    paths = _fixture(
        tmp_path,
        rows,
        results,
        trusted=_trusted_index(excluded_hashes=hashes),
        quarantine=_quarantine(
            queue_ids=["template_lab_next_batch_000001", "template_lab_next_batch_000002"],
            rows=[{"candidate_id": row["candidate_id"], "expression_hash": expr_hash} for row, expr_hash in zip(rows, hashes)],
        ),
    )

    run = _run(paths, max_submit=2)

    assert run.summary["planned_submit_queue_ids"] == [
        "template_lab_next_batch_0010_000001",
        "template_lab_next_batch_0010_000002",
    ]
    assert run.summary["existing_success_untrusted_blocked_skips"] == 3
    assert run.summary["skipped_limit_queue_ids"] == ["template_lab_next_batch_0010_000003"]


def test_batch_summary_includes_provenance_guard_counters(tmp_path):
    row = _queue_row()
    expr_hash = expression_hash(row["expression"])
    paths = _fixture(
        tmp_path,
        [row],
        [_success_result(row)],
        trusted=_trusted_index(untrusted_hashes=[expr_hash]),
        quarantine=_quarantine(),
    )

    summary = run_template_lab_batch_cycle(
        chunk_id="guard_0001",
        queue=paths["queue"],
        policy=paths["policy"],
        existing_results_glob=str(paths["results"]),
        results_dir=tmp_path / "results",
        reports_dir=tmp_path / "reports",
        dry_run=True,
        max_items=1,
        max_submit=1,
        trusted_result_index=paths["trusted"],
        collision_quarantine=paths["quarantine"],
    )

    assert summary["trusted_result_index_loaded"] is True
    assert summary["collision_quarantine_loaded"] is True
    assert summary["existing_success_untrusted_blocked_skips"] >= 1
    assert summary["planned_submit_queue_ids"] == [row["queue_id"]]


def test_dry_run_makes_no_submit_or_poll_call_and_keeps_raw_result_file(tmp_path):
    row = _queue_row()
    paths = _fixture(
        tmp_path,
        [row],
        [_success_result(row)],
        trusted=_trusted_index(untrusted_hashes=[expression_hash(row["expression"])]),
        quarantine=_quarantine(),
    )

    run = _run(paths)

    assert paths["results"].exists()
    assert run.summary["submit_attempts"] == 0
    assert run.summary["poll_attempts"] == 0
    assert run.summary["submitted_alpha"] is False
    assert run.summary["database_written"] is False


def test_balanced_queue_ids_keep_legacy_success_skip_when_guard_missing(tmp_path):
    row = _queue_row(queue_id="template_lab_queue_000357", candidate_id="balanced_candidate")
    paths = _fixture(tmp_path, [row], [_success_result(row)])

    run = _run(paths, trusted_result_index=tmp_path / "missing_trusted.json", collision_quarantine=tmp_path / "missing_quarantine.json")

    assert run.summary["trusted_result_index_loaded"] is False
    assert run.summary["skipped_existing_success_queue_ids"] == ["template_lab_queue_000357"]
