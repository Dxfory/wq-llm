import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "generation_two" / "tools"
CORE_DIR = ROOT / "generation_two" / "core"
for module_path in (str(TOOLS_DIR), str(CORE_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

import run_template_lab_batch_cycle as batch
from run_template_lab_simulation_stateful import run_template_lab_simulation_stateful


def _fake_run(mode):
    summary = {
        "mode": mode,
        "planned_submit_queue_ids": ["template_lab_queue_000201"] if "submit" in mode else [],
        "planned_poll_queue_ids": ["template_lab_queue_000096"] if "poll" in mode else [],
    }
    return SimpleNamespace(results=[], state_records=[], summary=summary)


def _write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def test_batch_cycle_dry_run_does_not_call_api_and_resolves_chunk_id(tmp_path):
    calls = []

    def fake_stateful(**kwargs):
        calls.append(kwargs)
        return _fake_run("dry_run_submit_only" if kwargs["submit_only"] else "dry_run_poll_only")

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="0002",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        dry_run=True,
        verbose=False,
        stateful_runner=fake_stateful,
    )

    assert summary["queue_path"].endswith("template_lab_smoke_chunk_0002.jsonl")
    assert len(calls) == 2
    assert all(call["execute"] is False for call in calls)
    assert summary["worldquant_api_called_by_orchestrator"] is False
    assert summary["planned_submit_queue_ids"] == ["template_lab_queue_000201"]
    assert summary["planned_poll_queue_ids"] == ["template_lab_queue_000096"]


def test_batch_cycle_submit_only_calls_stateful_submit_only_not_poll(tmp_path):
    calls = []

    def fake_stateful(**kwargs):
        calls.append(kwargs)
        return _fake_run("execute_submit_only")

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="0002",
        queue=tmp_path / "queue.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        execute_submit=True,
        stateful_runner=fake_stateful,
    )

    assert len(calls) == 1
    assert calls[0]["execute"] is True
    assert calls[0]["submit_only"] is True
    assert calls[0]["poll_only"] is False
    assert "submit_timeout_seconds" in calls[0]
    assert calls[0]["submit_cooldown_seconds"] == 0
    assert calls[0]["checkpoint_summary_path"].name == "template_lab_submit_only_summary_chunk_0002_p5h.md"
    assert calls[0]["continue_on_submit_timeout"] is False
    assert summary["planned_submit_queue_ids"] == ["template_lab_queue_000201"]
    assert summary["submit_cooldown_seconds"] == 0


def test_batch_cycle_passes_submit_timeout_and_continue_flag(tmp_path):
    calls = []

    def fake_stateful(**kwargs):
        calls.append(kwargs)
        run = _fake_run("execute_submit_only")
        run.summary["submit_timeout_queue_ids"] = ["template_lab_queue_000225"]
        run.summary["submit_hard_timeouts"] = 1
        return run

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="0002",
        queue=tmp_path / "queue.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        execute_submit=True,
        submit_timeout_seconds=9,
        continue_on_submit_timeout=True,
        stateful_runner=fake_stateful,
    )

    assert calls[0]["submit_timeout_seconds"] == 9
    assert calls[0]["continue_on_submit_timeout"] is True
    assert summary["submit_timeout_seconds"] == 9
    assert summary["submit_timeout_queue_ids"] == ["template_lab_queue_000225"]
    assert summary["submit_hard_timeouts"] == 1


def test_batch_cycle_interrupt_during_wait_writes_submit_summary_and_recommends_poll(tmp_path):
    submit_summary = {
        "mode": "execute_submit_only",
        "planned_submit_queue_ids": ["template_lab_queue_000201"],
        "planned_poll_queue_ids": [],
        "submit_success_queue_ids": ["template_lab_queue_000201"],
        "submit_timeout_queue_ids": [],
        "submit_hard_timeouts": 0,
        "input_queue_rows": 1,
        "considered_queue_rows": 1,
        "existing_result_rows_loaded": 0,
        "submit_cooldown_seconds": 0,
        "recommended_poll_only_command": "python poll-only",
        "recommended_bridge_command": "python bridge",
        "recommended_submit_only_command": "python submit-only",
    }

    def fake_stateful(**kwargs):
        return SimpleNamespace(results=[{"queue_id": "template_lab_queue_000201"}], state_records=[], summary=dict(submit_summary))

    def interrupting_sleep(seconds):
        raise KeyboardInterrupt()

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="0002",
        queue=tmp_path / "queue.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        execute_submit=True,
        execute_poll=True,
        wait_seconds=1,
        submit_cooldown_seconds=0,
        stateful_runner=fake_stateful,
        sleeper=interrupting_sleep,
    )

    written_summary = tmp_path / "template_lab_submit_only_summary_chunk_0002_p5h.md"
    assert summary["stop_reason"] == "interrupted_during_cooldown"
    assert summary["bridge_skipped_reason"] == "interrupted_during_cooldown"
    assert written_summary.exists()
    assert "interrupted_during_cooldown" in written_summary.read_text(encoding="utf-8")
    assert summary["recommended_commands"]["poll_only_bridge"].endswith("--poll-attempts 1 --verbose")


def test_batch_cycle_poll_only_calls_stateful_poll_only_not_submit(tmp_path):
    calls = []

    def fake_stateful(**kwargs):
        calls.append(kwargs)
        return _fake_run("execute_poll_only")

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="0002",
        queue=tmp_path / "queue.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        execute_poll=True,
        stateful_runner=fake_stateful,
    )

    assert len(calls) == 1
    assert calls[0]["execute"] is True
    assert calls[0]["submit_only"] is False
    assert calls[0]["poll_only"] is True
    assert calls[0]["poll_once"] is True
    assert calls[0]["long_poll"] is False
    assert summary["planned_poll_queue_ids"] == ["template_lab_queue_000096"]
    assert summary["poll_mode"] == "poll_once"


def test_batch_cycle_long_poll_is_explicit(tmp_path):
    calls = []

    def fake_stateful(**kwargs):
        calls.append(kwargs)
        return _fake_run("execute_poll_only_long_poll")

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="0002",
        queue=tmp_path / "queue.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        execute_poll=True,
        long_poll=True,
        stateful_runner=fake_stateful,
    )

    assert calls[0]["poll_once"] is False
    assert calls[0]["long_poll"] is True
    assert summary["poll_mode"] == "long_poll"


def test_batch_cycle_passes_retry_poll_failed_flag(tmp_path):
    calls = []

    def fake_stateful(**kwargs):
        calls.append(kwargs)
        return _fake_run("execute_poll_only")

    batch.run_template_lab_batch_cycle(
        chunk_id="0002",
        queue=tmp_path / "queue.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        execute_poll=True,
        retry_poll_failed=True,
        stateful_runner=fake_stateful,
    )

    assert calls[0]["retry_poll_failed"] is True


def test_batch_cycle_passes_fetch_missing_alpha_details_flag(tmp_path):
    calls = []

    def fake_stateful(**kwargs):
        calls.append(kwargs)
        return _fake_run("execute_fetch_missing_alpha_details")

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="0002",
        queue=tmp_path / "queue.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        fetch_missing_alpha_details=True,
        stateful_runner=fake_stateful,
    )

    assert len(calls) == 1
    assert calls[0]["execute"] is True
    assert calls[0]["submit_only"] is False
    assert calls[0]["poll_only"] is False
    assert calls[0]["fetch_missing_alpha_details"] is True
    assert summary["actions"] == ["fetch_missing_alpha_details"]


def test_fetch_missing_no_candidates_does_not_overwrite_useful_poll_output(tmp_path):
    poll = tmp_path / "template_lab_poll_only_results_chunk_balanced_0002_p5h.jsonl"
    poll.write_text(json.dumps({"queue_id": "template_lab_queue_000357", "simulation_status": "simulation_succeeded"}) + "\n", encoding="utf-8")

    def fake_stateful(**kwargs):
        return SimpleNamespace(
            results=[],
            state_records=[],
            summary={
                "mode": "execute_fetch_missing_alpha_details",
                "planned_submit_queue_ids": [],
                "planned_poll_queue_ids": [],
                "fetch_missing_alpha_details_candidates": [],
                "planned_fetch_missing_alpha_details_queue_ids": [],
                "planned_fetch_missing_alpha_details_alpha_ids": [],
                "stop_reason": "no_missing_alpha_details_candidates",
            },
        )

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="balanced_0002",
        queue=tmp_path / "queue.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        fetch_missing_alpha_details=True,
        stateful_runner=fake_stateful,
    )

    assert poll.read_text(encoding="utf-8").strip()
    assert "template_lab_queue_000357" in poll.read_text(encoding="utf-8")
    assert summary["actions"] == ["fetch_missing_alpha_details"]
    assert summary["planned_fetch_missing_alpha_details_queue_ids"] == []


def test_batch_dry_run_reports_completed_alpha_detail_fetch_not_submit(tmp_path):
    queue = tmp_path / "queue.jsonl"
    submit_results = tmp_path / "template_lab_submit_only_results_chunk_balanced_0001_p5h.jsonl"
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"policy_status": "controlled_simulation"}), encoding="utf-8")
    _write_jsonl(
        queue,
        [
            {"queue_id": "template_lab_queue_000110", "candidate_id": "cand_110", "template_id": "tpl_1", "expression": "rank(close)"},
            {"queue_id": "template_lab_queue_000126", "candidate_id": "cand_126", "template_id": "tpl_2", "expression": "rank(open)"},
        ],
    )
    _write_jsonl(
        submit_results,
        [
            {
                "queue_id": "template_lab_queue_000110",
                "candidate_id": "cand_110",
                "template_id": "tpl_1",
                "expression": "rank(close)",
                "simulation_status": "simulation_succeeded",
                "alpha_id": "N1AmK96L",
                "simulation_url": "https://progress.test/110",
                "sharpe": None,
                "fitness": None,
                "returns": None,
                "turnover": None,
                "drawdown": None,
            }
        ],
    )

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="balanced_0001",
        queue=queue,
        policy=policy,
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        dry_run=True,
        max_items=2,
        max_submit=2,
    )

    assert summary["planned_submit_queue_ids"] == ["template_lab_queue_000126"]
    assert summary["planned_poll_queue_ids"] == []
    assert summary["planned_fetch_missing_alpha_details_queue_ids"] == ["template_lab_queue_000110"]
    assert summary["planned_fetch_missing_alpha_details_alpha_ids"] == ["N1AmK96L"]
    assert summary["skipped_resubmit_completed_alpha_rows"] == 1


def test_batch_dry_run_duplicate_expression_keeps_pending_queue_as_poll_candidate(tmp_path):
    queue = tmp_path / "queue.jsonl"
    submit_results = tmp_path / "template_lab_submit_only_results_chunk_balanced_0002_p5h.jsonl"
    policy = tmp_path / "policy.json"
    expression = "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))"
    policy.write_text(json.dumps({"policy_status": "controlled_simulation"}), encoding="utf-8")
    _write_jsonl(
        queue,
        [
            {"queue_id": "template_lab_queue_000302", "candidate_id": "cand_302", "template_id": "tpl_1", "expression": expression},
            {"queue_id": "template_lab_queue_000357", "candidate_id": "cand_357", "template_id": "tpl_1", "expression": expression},
        ],
    )
    _write_jsonl(
        submit_results,
        [
            {
                "queue_id": "template_lab_queue_000302",
                "candidate_id": "cand_302",
                "template_id": "tpl_1",
                "expression": expression,
                "simulation_status": "poll_once_pending",
                "alpha_id": "",
                "simulation_url": "https://api.worldquantbrain.com/simulations/1DdihJeu15fK8NhouNiZEVf",
                "raw_result_summary": {"state_classification": "pending_or_running_with_progress_url"},
            },
            {
                "queue_id": "template_lab_queue_000357",
                "candidate_id": "cand_357",
                "template_id": "tpl_1",
                "expression": expression,
                "simulation_status": "simulation_succeeded",
                "alpha_id": "d5dL53XJ",
                "simulation_url": "https://api.worldquantbrain.com/simulations/1L78KD5bz4LN9ak1h7SNsTaa",
                "sharpe": 0.42,
                "fitness": 0.1,
                "returns": 0.0867,
                "turnover": 1.6506,
                "drawdown": 0.6818,
                "margin": 0.000105,
                "long_count": 11,
                "short_count": 12,
            },
        ],
    )

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="balanced_0002",
        queue=queue,
        policy=policy,
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        dry_run=True,
        max_items=2,
        max_submit=2,
        max_poll=2,
    )

    assert summary["planned_submit_queue_ids"] == []
    assert summary["planned_poll_queue_ids"] == ["template_lab_queue_000302"]
    assert summary["skipped_existing_success_queue_ids"] == ["template_lab_queue_000357"]
    assert summary["planned_fetch_missing_alpha_details_queue_ids"] == []


def test_batch_dry_run_loads_chunk_submit_output_as_poll_candidates(tmp_path):
    queue = tmp_path / "queue.jsonl"
    submit_results = tmp_path / "template_lab_submit_only_results_chunk_balanced_0001_p5h.jsonl"
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"policy_status": "controlled_simulation"}), encoding="utf-8")
    _write_jsonl(
        queue,
        [
            {"queue_id": "template_lab_queue_000126", "candidate_id": "cand_126", "template_id": "tpl_1", "expression": "rank(close)"},
            {"queue_id": "template_lab_queue_000295", "candidate_id": "cand_295", "template_id": "tpl_2", "expression": "rank(open)"},
        ],
    )
    _write_jsonl(
        submit_results,
        [
            {
                "queue_id": "template_lab_queue_000126",
                "candidate_id": "cand_126",
                "template_id": "tpl_1",
                "expression": "rank(close)",
                "simulation_status": "submitted_pending_monitor",
                "alpha_id": "",
                "simulation_url": "https://progress.test/126",
                "error_message": "submit_only_checkpointed_progress_url",
            },
            {
                "queue_id": "template_lab_queue_000295",
                "candidate_id": "cand_295",
                "template_id": "tpl_2",
                "expression": "rank(open)",
                "simulation_status": "skipped_existing_pending_running_progress_url",
                "alpha_id": "",
                "simulation_url": "https://progress.test/295",
                "error_message": "existing_progress_url_not_resubmitted_use_poll_only",
                "raw_result_summary": {"state_classification": "pending_or_running_with_progress_url"},
            },
        ],
    )

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="balanced_0001",
        queue=queue,
        policy=policy,
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        dry_run=True,
        max_items=2,
        max_submit=2,
        max_poll=2,
    )

    assert summary["planned_submit_queue_ids"] == []
    assert summary["planned_poll_queue_ids"] == ["template_lab_queue_000126", "template_lab_queue_000295"]


def test_planner_advances_past_poll_later_failed_by_default(tmp_path):
    queue = tmp_path / "queue.jsonl"
    policy = tmp_path / "policy.json"
    existing = tmp_path / "existing.jsonl"
    policy.write_text(json.dumps({"policy_status": "controlled_simulation"}), encoding="utf-8")
    _write_jsonl(
        queue,
        [
            {"queue_id": "template_lab_queue_000185", "candidate_id": "cand_185", "template_id": "tpl_1", "expression": "rank(close)"},
            {"queue_id": "template_lab_queue_000358", "candidate_id": "cand_358", "template_id": "tpl_2", "expression": "rank(open)"},
        ],
    )
    _write_jsonl(
        existing,
        [
            {
                "queue_id": "template_lab_queue_000185",
                "candidate_id": "cand_185",
                "template_id": "tpl_1",
                "expression": "rank(close)",
                "simulation_status": "poll_later_failed",
                "error_type": "poll_later_failed",
                "error_message": "poll_later_failed",
                "simulation_url": "https://progress.test/185",
                "alpha_id": "",
            }
        ],
    )

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy,
        existing_results_glob=str(existing),
        max_items=2,
        max_submit=1,
        execute=False,
        submit_only=True,
        poll_only=False,
        verbose=False,
    )

    assert run.summary["planned_submit_queue_ids"] == ["template_lab_queue_000358"]
    assert run.summary["planned_poll_queue_ids"] == []
    assert run.summary["poll_failed_blocked_queue_ids"] == ["template_lab_queue_000185"]
    assert run.summary["remaining_unprocessed_candidates_count"] == 0
    assert {"queue_id": "template_lab_queue_000185", "reason": "poll_failed_lifecycle_retry_requires_flag"} in run.summary["blocked_candidates"]


def test_planner_retries_poll_failed_only_when_explicit(tmp_path):
    queue = tmp_path / "queue.jsonl"
    policy = tmp_path / "policy.json"
    existing = tmp_path / "existing.jsonl"
    policy.write_text(json.dumps({"policy_status": "controlled_simulation"}), encoding="utf-8")
    _write_jsonl(queue, [{"queue_id": "template_lab_queue_000185", "candidate_id": "cand_185", "template_id": "tpl_1", "expression": "rank(close)"}])
    _write_jsonl(
        existing,
        [
            {
                "queue_id": "template_lab_queue_000185",
                "candidate_id": "cand_185",
                "template_id": "tpl_1",
                "expression": "rank(close)",
                "simulation_status": "poll_later_failed",
                "error_type": "poll_later_failed",
                "error_message": "poll_later_failed",
                "simulation_url": "https://progress.test/185",
                "alpha_id": "",
            }
        ],
    )

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy,
        existing_results_glob=str(existing),
        max_items=1,
        max_poll=1,
        execute=False,
        submit_only=False,
        poll_only=True,
        poll_once=True,
        retry_poll_failed=True,
        verbose=False,
    )

    assert run.summary["planned_poll_queue_ids"] == ["template_lab_queue_000185"]
    assert run.summary["poll_failed_blocked_queue_ids"] == []


def test_batch_cycle_does_not_bridge_when_poll_result_missing(tmp_path):
    bridge_calls = []

    def fake_stateful(**kwargs):
        return _fake_run("execute_poll_only")

    def fake_bridge(**kwargs):
        bridge_calls.append(kwargs)
        return {}

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="0002",
        queue=tmp_path / "queue.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        run_bridge=True,
        stateful_runner=fake_stateful,
        bridge_runner=fake_bridge,
    )

    assert bridge_calls == []
    assert summary["bridge_skipped_reason"] == "poll_result_missing_or_empty"


def test_batch_cycle_runs_bridge_with_chunk_specific_paths_when_poll_has_rows(tmp_path):
    poll = tmp_path / "template_lab_poll_only_results_chunk_0002_p5h.jsonl"
    poll.write_text(json.dumps({"queue_id": "q1"}) + "\n", encoding="utf-8")
    bridge_calls = []

    def fake_bridge(**kwargs):
        bridge_calls.append(kwargs)
        return {"empty_input_detected": False, "outputs_not_overwritten": False}

    summary = batch.run_template_lab_batch_cycle(
        chunk_id="0002",
        queue=tmp_path / "queue.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        run_bridge=True,
        bridge_runner=fake_bridge,
    )

    assert len(bridge_calls) == 1
    assert str(bridge_calls[0]["summary_out"]).endswith("template_lab_result_bridge_summary_chunk_0002_p5h.md")
    assert str(bridge_calls[0]["quality_summary_out"]).endswith("template_lab_quality_gate_summary_chunk_0002_p5h.md")
    assert str(bridge_calls[0]["template_feedback_summary_out"]).endswith("template_lab_template_feedback_summary_chunk_0002_p5h.md")
    assert summary["bridge_skipped_reason"] == ""


def test_batch_cycle_balanced_chunk_uses_chunk_specific_reports(tmp_path):
    poll = tmp_path / "template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl"
    poll.write_text(json.dumps({"queue_id": "template_lab_queue_000185"}) + "\n", encoding="utf-8")
    bridge_calls = []

    def fake_bridge(**kwargs):
        bridge_calls.append(kwargs)
        return {"empty_input_detected": False, "outputs_not_overwritten": False}

    batch.run_template_lab_batch_cycle(
        chunk_id="balanced_0001",
        queue=tmp_path / "template_lab_balanced_chunk_0001.jsonl",
        policy=tmp_path / "policy.json",
        existing_results_glob=str(tmp_path / "missing_*.jsonl"),
        results_dir=tmp_path,
        reports_dir=tmp_path,
        run_bridge=True,
        bridge_runner=fake_bridge,
    )

    assert len(bridge_calls) == 1
    assert str(bridge_calls[0]["summary_out"]).endswith("template_lab_result_bridge_summary_chunk_balanced_0001_p5h.md")
    assert str(bridge_calls[0]["quality_summary_out"]).endswith("template_lab_quality_gate_summary_chunk_balanced_0001_p5h.md")
    assert str(bridge_calls[0]["template_feedback_summary_out"]).endswith("template_lab_template_feedback_summary_chunk_balanced_0001_p5h.md")


def test_no_worldquant_api_gui_templategenerator_ollama_openai_imports():
    source = inspect.getsource(batch)
    imports = "\n".join(
        line for line in source.splitlines() if line.lstrip().startswith("import ") or line.lstrip().startswith("from ")
    ).lower()
    assert "templategenerator" not in imports
    assert "template_generator" not in imports
    assert "ollama" not in imports
    assert "openai" not in imports
    assert "gui" not in imports
    assert "sqlite3" not in imports


def test_no_submit_alpha_endpoint_string():
    source = inspect.getsource(batch)
    for token in ["/submit_alpha", "/submit-alpha", "submitAlpha", "submit_alpha("]:
        assert token not in source
