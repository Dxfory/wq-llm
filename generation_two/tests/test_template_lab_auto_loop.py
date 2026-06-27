from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_auto_loop import (
    AutoLoopConfig,
    normalize_chunk_id,
    resolve_chunk_sequence,
    run_template_lab_auto_loop,
)


def _write_chunk(path: Path, queue_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"queue_id": queue_id, "expression": f"rank({queue_id})", "auto_submit_allowed": False} for queue_id in queue_ids]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _config(tmp_path, **overrides) -> AutoLoopConfig:
    queue_dir = tmp_path / "chunks"
    memory = tmp_path / "memory"
    reports = tmp_path / "reports"
    values = {
        "queue_dir": queue_dir,
        "start_chunk": "balanced_0003",
        "max_chunks": 2,
        "max_cycles": 3,
        "max_submit_per_cycle": 2,
        "max_poll_per_cycle": 5,
        "sleep_seconds": 0,
        "dry_run": True,
        "execute": False,
        "state_out": memory / "template_lab_auto_loop_state.json",
        "summary_out": reports / "template_lab_auto_loop_summary.md",
        "results_dir": memory / "template_lab_simulation_results",
        "reports_dir": reports,
        "existing_results_glob": str(memory / "template_lab_simulation_results" / "template_lab_*.jsonl"),
    }
    values.update(overrides)
    config = AutoLoopConfig(**values)
    return config


class FakeBatchRunner:
    def __init__(self, plans):
        self.plans = list(plans)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("dry_run"):
            if self.plans:
                plan = dict(self.plans.pop(0))
            else:
                plan = {}
            return {
                "chunk_id": kwargs["chunk_id"],
                "planned_submit_queue_ids": [],
                "planned_poll_queue_ids": [],
                "poll_candidates_queue_ids": [],
                "next_eligible_submit_candidates": [],
                "poll_failed_blocked_queue_ids": [],
                "skipped_existing_success_queue_ids": [],
                **plan,
            }
        action = "poll" if kwargs.get("execute_poll") else "submit" if kwargs.get("execute_submit") else "other"
        return {
            "chunk_id": kwargs["chunk_id"],
            "action": action,
            "planned_submit_queue_ids": [],
            "planned_poll_queue_ids": [],
            "poll_candidates_queue_ids": [],
            "next_eligible_submit_candidates": [],
            "submit_success_queue_ids": ["submitted_1"] if action == "submit" else [],
            "completed_successes": 0,
            "still_running": 0,
            "submit_alpha_performed": False,
            "worldquant_api_called_by_orchestrator": False,
        }


def test_resolves_balanced_chunk_path(tmp_path):
    queue_dir = tmp_path / "chunks"
    _write_chunk(queue_dir / "template_lab_balanced_chunk_0002.jsonl", ["old"])
    _write_chunk(queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["a"])
    _write_chunk(queue_dir / "template_lab_balanced_chunk_0004.jsonl", ["b"])

    chunks = resolve_chunk_sequence(queue_dir, "balanced_0003", 2)

    assert normalize_chunk_id("3") == "balanced_0003"
    assert [row["chunk_id"] for row in chunks] == ["balanced_0003", "balanced_0004"]
    assert chunks[0]["queue_path"].endswith("template_lab_balanced_chunk_0003.jsonl")


def test_dry_run_mode_does_not_execute_external_api(tmp_path):
    config = _config(tmp_path, dry_run=True, execute=False)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["template_lab_queue_000210"])
    runner = FakeBatchRunner([{"planned_poll_queue_ids": ["template_lab_queue_000210"]}])

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert state["mode"] == "dry_run"
    assert state["cycles"][0]["action"] == "poll"
    assert len(runner.calls) == 1
    assert runner.calls[0]["dry_run"] is True
    assert state["assurance"]["external_api_called_by_dry_run"] is False


def test_auto_loop_prefers_poll_candidates_before_new_submit(tmp_path):
    config = _config(tmp_path)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["template_lab_queue_000210", "template_lab_queue_000436"])
    runner = FakeBatchRunner(
        [
            {
                "planned_poll_queue_ids": ["template_lab_queue_000210"],
                "planned_submit_queue_ids": ["template_lab_queue_000436"],
                "next_eligible_submit_candidates": ["template_lab_queue_000436"],
            }
        ]
    )

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert state["cycles"][0]["action"] == "poll"
    assert state["cycles"][0]["planned_poll_queue_ids"] == ["template_lab_queue_000210"]


def test_auto_loop_submits_only_up_to_max_submit_per_cycle(tmp_path):
    config = _config(tmp_path, dry_run=False, execute=True, max_submit_per_cycle=2, max_cycles=1)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["a", "b", "c"])
    runner = FakeBatchRunner([{"planned_submit_queue_ids": ["a", "b"], "next_eligible_submit_candidates": ["a", "b"]}])

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    submit_call = runner.calls[1]
    assert submit_call["execute_submit"] is True
    assert submit_call["max_submit"] == 2
    assert state["totals"]["submit_attempts"] == 2


def test_auto_loop_advances_to_next_chunk_when_current_complete(tmp_path):
    config = _config(tmp_path, dry_run=False, execute=True, max_cycles=2, max_chunks=2)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["done"])
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0004.jsonl", ["next"])
    runner = FakeBatchRunner(
        [
            {},
            {"planned_submit_queue_ids": ["next"], "next_eligible_submit_candidates": ["next"]},
        ]
    )

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert state["cycles"][0]["chunk_id"] == "balanced_0004"
    assert state["cycles"][0]["action"] == "submit"


def test_auto_loop_stops_on_submit_review(tmp_path):
    config = _config(tmp_path, dry_run=False, execute=True, stop_on_submit_review=True, max_cycles=2)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["poll"])

    def runner(**kwargs):
        if kwargs.get("dry_run"):
            return {"planned_poll_queue_ids": ["poll"], "poll_candidates_queue_ids": ["poll"]}
        quality = config.results_dir / "template_lab_quality_gate_results_chunk_balanced_0003_p5h.jsonl"
        quality.parent.mkdir(parents=True, exist_ok=True)
        quality.write_text(json.dumps({"gate_decision": "submit_review"}) + "\n", encoding="utf-8")
        return {"completed_successes": 1, "still_running": 0}

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert state["stopped_reason"] == "submit_review_detected"
    assert state["totals"]["submit_review_count"] == 1


def test_auto_loop_stops_on_unknown_review_unless_allowed(tmp_path):
    config = _config(tmp_path, dry_run=False, execute=True, allow_unknown_review=False, max_cycles=2)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["poll"])

    def runner(**kwargs):
        if kwargs.get("dry_run"):
            return {"planned_poll_queue_ids": ["poll"], "poll_candidates_queue_ids": ["poll"]}
        quality = config.results_dir / "template_lab_quality_gate_results_chunk_balanced_0003_p5h.jsonl"
        quality.parent.mkdir(parents=True, exist_ok=True)
        quality.write_text(json.dumps({"gate_decision": "unknown_review"}) + "\n", encoding="utf-8")
        return {"completed_successes": 1, "still_running": 0}

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert state["stopped_reason"] == "unknown_review_detected"
    assert state["totals"]["unknown_review_count"] == 1


def test_auto_loop_allows_unknown_review_when_explicit(tmp_path):
    config = _config(tmp_path, dry_run=False, execute=True, allow_unknown_review=True, max_cycles=1)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["poll"])

    def runner(**kwargs):
        if kwargs.get("dry_run"):
            return {"planned_poll_queue_ids": ["poll"], "poll_candidates_queue_ids": ["poll"]}
        quality = config.results_dir / "template_lab_quality_gate_results_chunk_balanced_0003_p5h.jsonl"
        quality.parent.mkdir(parents=True, exist_ok=True)
        quality.write_text(json.dumps({"gate_decision": "unknown_review"}) + "\n", encoding="utf-8")
        return {"completed_successes": 1, "still_running": 0}

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert state["stopped_reason"] == "max_cycles_reached"
    assert state["totals"]["unknown_review_count"] == 1


def test_auto_loop_does_not_retry_poll_later_failed_without_flag(tmp_path):
    config = _config(tmp_path)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["template_lab_queue_000302"])
    runner = FakeBatchRunner([{"poll_failed_blocked_queue_ids": ["template_lab_queue_000302"]}])

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert state["cycles_run"] == 0
    assert runner.calls[0]["retry_poll_failed"] is False


def test_auto_loop_passes_retry_poll_failed_when_explicit(tmp_path):
    config = _config(tmp_path, retry_poll_failed=True)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["template_lab_queue_000302"])
    runner = FakeBatchRunner([{"planned_poll_queue_ids": ["template_lab_queue_000302"]}])

    run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert runner.calls[0]["retry_poll_failed"] is True


def test_auto_loop_does_not_resubmit_existing_success_or_pending_progress(tmp_path):
    config = _config(tmp_path)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["success", "pending"])
    runner = FakeBatchRunner(
        [
            {
                "skipped_existing_success_queue_ids": ["success"],
                "planned_poll_queue_ids": ["pending"],
                "poll_candidates_queue_ids": ["pending"],
                "planned_submit_queue_ids": [],
            }
        ]
    )

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert state["cycles"][0]["action"] == "poll"
    assert state["cycles"][0]["skipped_existing_success_queue_ids"] == ["success"]
    assert state["cycles"][0]["planned_submit_queue_ids"] == []


def test_auto_loop_preserves_duplicate_expression_queue_isolation_from_batch_plan(tmp_path):
    config = _config(tmp_path)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["template_lab_queue_000302", "template_lab_queue_000357"])
    runner = FakeBatchRunner(
        [
            {
                "planned_poll_queue_ids": ["template_lab_queue_000302"],
                "skipped_existing_success_queue_ids": ["template_lab_queue_000357"],
            }
        ]
    )

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert state["cycles"][0]["planned_poll_queue_ids"] == ["template_lab_queue_000302"]
    assert state["cycles"][0]["skipped_existing_success_queue_ids"] == ["template_lab_queue_000357"]


def test_auto_loop_preserves_p5t_existing_success_metrics_in_summary(tmp_path):
    config = _config(tmp_path, dry_run=False, execute=True, max_cycles=1)
    _write_chunk(config.queue_dir / "template_lab_balanced_chunk_0003.jsonl", ["poll"])

    def runner(**kwargs):
        if kwargs.get("dry_run"):
            return {"planned_poll_queue_ids": ["poll"], "poll_candidates_queue_ids": ["poll"]}
        quality = config.results_dir / "template_lab_quality_gate_results_chunk_balanced_0003_p5h.jsonl"
        quality.parent.mkdir(parents=True, exist_ok=True)
        quality.write_text(json.dumps({"gate_decision": "retry_or_ignore"}) + "\n", encoding="utf-8")
        return {
            "completed_successes": 0,
            "bridge": {"summary": {"bridge_status_distribution": {"existing_success_skipped_with_metrics": 1}}},
        }

    state = run_template_lab_auto_loop(config, batch_cycle_runner=runner, sleeper=lambda _: None)

    assert state["cycles"][0]["bridge_status_distribution"] == {"existing_success_skipped_with_metrics": 1}
    assert state["totals"]["retry_or_ignore_count"] == 1


def test_no_submit_alpha_endpoint_string():
    root = Path(__file__).resolve().parents[1]
    files = [
        root / "core" / "template_lab_auto_loop.py",
        root / "tools" / "run_template_lab_auto_loop.py",
    ]
    forbidden = ["/submit_alpha", "/submit-alpha", "submitAlpha", "submit_alpha("]
    text = "\n".join(path.read_text(encoding="utf-8") for path in files)
    for value in forbidden:
        assert value not in text
