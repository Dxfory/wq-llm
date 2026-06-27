import inspect
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

import run_template_lab_simulation_stateful as stateful_cli
import template_lab_simulation_state as state_core
from run_template_lab_simulation_stateful import (
    render_markdown_summary,
    render_state_summary,
    run_template_lab_simulation_stateful,
    write_jsonl,
    write_text,
)


NOW = "2026-05-21T00:00:00+00:00"


@dataclass
class FakeSimulationResult:
    success: bool
    alpha_id: str = ""
    sharpe: float = 0.0
    fitness: float = 0.0
    returns: float = 0.0
    turnover: float = 0.0
    drawdown: float = 0.0
    margin: float = 0.0
    longCount: int = 0
    shortCount: int = 0
    error_message: str = ""
    error_classification: str = ""
    simulation_url: str = ""
    raw_data: str = ""
    checks: str = ""


class FakeSimulator:
    def __init__(self, monitor_result=None):
        self.region_configs = {}
        self.submit_calls = []
        self.monitor_calls = []
        self.monitor_result = monitor_result or FakeSimulationResult(
            success=True,
            alpha_id="alpha_polled",
            sharpe=0.8,
            fitness=0.4,
            returns=0.02,
            turnover=0.1,
            drawdown=0.03,
            margin=0.001,
            longCount=100,
            shortCount=100,
            simulation_url="https://progress.test/submitted",
            raw_data=json.dumps({"poll_count": 1}),
        )

    def submit_simulation(self, expression, region, settings):
        self.submit_calls.append((expression, region, settings))
        return "https://progress.test/submitted"

    def monitor_simulation(self, progress_url, expression, region, settings, **kwargs):
        self.monitor_calls.append((progress_url, expression, region, settings))
        result = self.monitor_result
        if not result.simulation_url:
            result.simulation_url = progress_url
        return result


class PollOnceSimulator(FakeSimulator):
    def __init__(self, payload, alpha_details=None):
        super().__init__()
        self.poll_once_calls = []
        self.alpha_detail_calls = []
        self.payload = payload
        self.alpha_details = alpha_details

    def poll_simulation_once(self, progress_url, expression, region, settings):
        self.poll_once_calls.append((progress_url, expression, region, settings))
        return self.payload

    def fetch_alpha_details(self, alpha_id):
        self.alpha_detail_calls.append(alpha_id)
        if isinstance(self.alpha_details, dict) and alpha_id in self.alpha_details:
            return self.alpha_details[alpha_id]
        return self.alpha_details


class RunningPollSimulator(FakeSimulator):
    def __init__(self):
        super().__init__(
            monitor_result=FakeSimulationResult(
                success=False,
                alpha_id="",
                error_message="status=RUNNING progress=35.0",
                simulation_url="https://progress.test/running",
                raw_data=json.dumps({"api_status": "RUNNING", "progress": 35.0, "progress_url": "https://progress.test/running"}),
            )
        )


class InterruptAfterSubmitSimulator(FakeSimulator):
    def monitor_simulation(self, progress_url, expression, region, settings, **kwargs):
        self.monitor_calls.append((progress_url, expression, region, settings))
        raise KeyboardInterrupt()


class InterruptBeforeProgressSimulator(FakeSimulator):
    def submit_simulation(self, expression, region, settings):
        self.submit_calls.append((expression, region, settings))
        raise KeyboardInterrupt()


class SubmitTimeoutSimulator(FakeSimulator):
    def submit_simulation(self, expression, region, settings):
        self.submit_calls.append((expression, region, settings))
        raise TimeoutError("read timed out")


class NoProgressSimulator(FakeSimulator):
    def submit_simulation(self, expression, region, settings):
        self.submit_calls.append((expression, region, settings))
        return None


def _policy(**overrides):
    payload = {
        "policy_status": "controlled_simulation",
        "auto_submit_allowed": False,
        "max_concurrent_simulations": 2,
        "max_batch_size": 10,
        "cooldown_seconds_between_runs": 0,
        "stop_on_error_count": 3,
        "stop_on_invalid_field": True,
        "stop_on_rate_limit": True,
    }
    payload.update(overrides)
    return payload


def _queue(index=1, **overrides):
    row = {
        "queue_id": f"template_lab_queue_{index:06d}",
        "candidate_id": f"tlab_candidate_{index:03d}",
        "template_id": "tpl_seed_price_volume_001",
        "expression": f"rank(ts_mean(close,{10 + index}))",
        "settings": {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SECTOR",
            "decay": 4,
            "truncation": 0.05,
            "pasteurization": "On",
            "language": "Fast Expression",
            "instrument_type": "Equity",
        },
        "auto_submit_allowed": False,
        "submitted_alpha": False,
    }
    row.update(overrides)
    return row


def _result_for(row, **overrides):
    result = {
        **row,
        "simulation_status": "simulation_succeeded",
        "alpha_id": f"alpha_{row['queue_id'][-6:]}",
        "simulation_url": f"https://progress.test/{row['queue_id']}",
        "sharpe": 1.0,
        "fitness": 0.5,
        "returns": 0.02,
        "turnover": 0.2,
        "drawdown": 0.03,
        "margin": 0.001,
        "long_count": 100,
        "short_count": 100,
        "error_message": "",
        "raw_result_summary": {"success": True},
        "submitted_alpha": False,
        "auto_submit_allowed": False,
    }
    result.update(overrides)
    return result


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fixture(tmp_path, rows=None, results=None, policy=None):
    queue = tmp_path / "queue.jsonl"
    policy_path = tmp_path / "policy.json"
    existing = tmp_path / "template_lab_existing.jsonl"
    _write_jsonl(queue, rows if rows is not None else [_queue()])
    _write_json(policy_path, policy if policy is not None else _policy())
    if results is not None:
        _write_jsonl(existing, results)
    return queue, policy_path, existing


def test_dry_run_performs_no_external_call_and_writes_no_runtime_api_output(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[])

    def fail_factory():
        raise AssertionError("dry-run must not create simulator")

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        max_items=1,
        execute=False,
        simulator_factory=fail_factory,
        now_utc=NOW,
    )

    assert run.summary["mode"] == "dry_run"
    assert run.summary["planned"] == 1
    assert run.summary["planned_new_submissions"] == 1
    assert run.summary["new_submissions"] == 1
    assert run.summary["planned_submit_queue_ids"] == ["template_lab_queue_000001"]
    assert run.results[0]["simulation_status"] == "dry_run_submit_planned"
    assert "api.worldquantbrain.com" not in json.dumps(run.results)


def test_dry_run_reports_planned_new_submissions_after_existing_skips(tmp_path):
    rows = [_queue(index=1), _queue(index=2), _queue(index=3), _queue(index=4), _queue(index=5)]
    existing_results = [_result_for(rows[0]), _result_for(rows[1]), _result_for(rows[2])]
    queue, policy_path, existing = _fixture(tmp_path, rows=rows, results=existing_results)

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        max_items=5,
        execute=False,
        now_utc=NOW,
    )

    assert run.summary["skipped_existing_successes"] == 3
    assert run.summary["resume_candidates"] == 0
    assert run.summary["planned_new_submissions"] == 2
    assert run.summary["new_submissions"] == 2
    assert run.summary["planned_submit_queue_ids"] == ["template_lab_queue_000004", "template_lab_queue_000005"]


def test_completed_success_skips_existing_in_wrapper(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[_result_for(row)])

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        max_items=1,
        execute=False,
        now_utc=NOW,
    )

    assert run.summary["skipped_existing_successes"] == 1
    assert run.results[0]["simulation_status"] == "skipped_existing_success_with_metrics"
    assert run.results[0]["alpha_id"].startswith("alpha_")
    assert run.results[0]["error_message"] == "existing_completed_success_with_alpha_id"
    assert run.results[0]["raw_result_summary"]["source_file"] == str(existing)
    assert run.results[0]["raw_result_summary"]["state_classification"] == state_core.STATE_COMPLETED_SUCCESS


def test_existing_success_skip_preserves_historical_metrics_in_wrapper(tmp_path):
    row = _queue(index=357, expression="rank(ts_delta(anl10_cpsnormal_increase_fy1,5))")
    prior = _result_for(
        row,
        alpha_id="d5dL53XJ",
        sharpe=0.42,
        fitness=0.1,
        returns=0.0867,
        turnover=1.6506,
        drawdown=0.6818,
        margin=0.000105,
        long_count=11,
        short_count=12,
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[prior])

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        max_items=1,
        execute=False,
        now_utc=NOW,
    )

    result = run.results[0]
    assert result["simulation_status"] == "skipped_existing_success_with_metrics"
    assert result["alpha_id"] == "d5dL53XJ"
    assert result["sharpe"] == 0.42
    assert result["fitness"] == 0.1
    assert result["returns"] == 0.0867
    assert result["turnover"] == 1.6506
    assert result["drawdown"] == 0.6818
    assert result["metric_preserved_from_existing_success"] is True


def test_duplicate_expression_pending_progress_remains_poll_candidate_not_success_skip(tmp_path):
    expression = "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))"
    pending_row = _queue(index=302, candidate_id="tlab_candidate_302", expression=expression)
    success_row = _queue(index=357, candidate_id="tlab_candidate_357", expression=expression)
    pending = _result_for(
        pending_row,
        simulation_status="poll_once_pending",
        alpha_id="",
        simulation_url="https://api.worldquantbrain.com/simulations/1DdihJeu15fK8NhouNiZEVf",
        sharpe=None,
        fitness=None,
        returns=None,
        turnover=None,
        drawdown=None,
        raw_result_summary={"state_classification": state_core.STATE_PENDING_RUNNING_WITH_PROGRESS_URL},
    )
    success = _result_for(success_row, alpha_id="d5dL53XJ", sharpe=0.42, fitness=0.1, returns=0.0867, turnover=1.6506, drawdown=0.6818)
    queue, policy_path, existing = _fixture(tmp_path, rows=[pending_row, success_row], results=[success, pending])

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        max_items=2,
        execute=False,
        poll_only=True,
        now_utc=NOW,
    )

    by_queue = {row["queue_id"]: row for row in run.results}
    assert run.summary["planned_poll_queue_ids"] == ["template_lab_queue_000302"]
    assert by_queue["template_lab_queue_000302"]["simulation_status"] == "dry_run_resume_planned"
    assert by_queue["template_lab_queue_000302"]["alpha_id"] == ""
    assert by_queue["template_lab_queue_000357"]["simulation_status"] == "skipped_existing_success_with_metrics"
    assert by_queue["template_lab_queue_000357"]["alpha_id"] == "d5dL53XJ"


def test_fetch_missing_alpha_details_ignores_duplicate_expression_pending_without_alpha(tmp_path):
    expression = "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))"
    pending_row = _queue(index=302, candidate_id="tlab_candidate_302", expression=expression)
    success_row = _queue(index=357, candidate_id="tlab_candidate_357", expression=expression)
    pending = _result_for(
        pending_row,
        simulation_status="poll_once_pending",
        alpha_id="",
        simulation_url="https://api.worldquantbrain.com/simulations/1DdihJeu15fK8NhouNiZEVf",
        sharpe=None,
        fitness=None,
        returns=None,
        turnover=None,
        drawdown=None,
        raw_result_summary={"state_classification": state_core.STATE_PENDING_RUNNING_WITH_PROGRESS_URL},
    )
    success_missing_metrics = _result_for(
        success_row,
        alpha_id="d5dL53XJ",
        sharpe=None,
        fitness=None,
        returns=None,
        turnover=None,
        drawdown=None,
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[pending_row], results=[success_missing_metrics, pending])

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        max_items=1,
        execute=False,
        fetch_missing_alpha_details=True,
        now_utc=NOW,
    )

    assert run.summary["planned_fetch_missing_alpha_details_queue_ids"] == []
    assert run.summary["planned_fetch_missing_alpha_details_alpha_ids"] == []
    assert run.results == []


def test_cli_fetch_missing_no_candidates_does_not_overwrite_existing_result_file(tmp_path):
    row = _queue(index=357)
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[])
    out = tmp_path / "poll_results.jsonl"
    summary_out = tmp_path / "summary.md"
    state_out = tmp_path / "state.jsonl"
    state_summary = tmp_path / "state_summary.md"
    out.write_text(json.dumps({"queue_id": "template_lab_queue_000357", "simulation_status": "simulation_succeeded"}) + "\n", encoding="utf-8")

    exit_code = stateful_cli.main(
        [
            "--queue",
            str(queue),
            "--policy",
            str(policy_path),
            "--existing-results-glob",
            str(existing),
            "--out",
            str(out),
            "--summary-out",
            str(summary_out),
            "--state-out",
            str(state_out),
            "--state-summary-out",
            str(state_summary),
            "--execute",
            "--fetch-missing-alpha-details",
            "--max-items",
            "1",
        ]
    )

    assert exit_code == 0
    assert _read_jsonl(out)[0]["queue_id"] == "template_lab_queue_000357"
    assert _read_jsonl(out)[0]["simulation_status"] == "simulation_succeeded"
    assert "no_missing_alpha_details_candidates" in summary_out.read_text(encoding="utf-8")


def test_timeout_with_progress_url_is_resume_candidate_before_submit(tmp_path):
    row = _queue()
    timeout = _result_for(
        row,
        simulation_status="simulation_failed",
        alpha_id="",
        simulation_url="https://progress.test/timeout",
        error_message="simulation_runtime_timeout",
        raw_result_summary={"success": False, "progress_url": "https://progress.test/timeout", "stale_progress_warning": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[timeout])

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        max_items=1,
        execute=False,
        resume_existing=True,
        now_utc=NOW,
    )

    assert run.summary["resume_candidates"] == 1
    assert run.results[0]["simulation_status"] == "dry_run_resume_planned"
    assert run.results[0]["simulation_url"] == "https://progress.test/timeout"


def test_fastexpr_failure_skipped_unless_retry_failed_in_wrapper(tmp_path):
    row = _queue()
    failed = _result_for(
        row,
        simulation_status="simulation_failed",
        alpha_id="",
        simulation_url="",
        error_message="FASTEXPR invalid expression: unknown variable",
        raw_result_summary={"success": False},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[failed])

    skipped = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=False,
        retry_failed=False,
        now_utc=NOW,
    )
    retried = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=False,
        retry_failed=True,
        now_utc=NOW,
    )

    assert skipped.results[0]["simulation_status"] == "skipped_existing_failed_invalid_expression"
    assert retried.results[0]["simulation_status"] == "dry_run_submit_planned"


def test_platform_api_failure_can_retry_in_wrapper(tmp_path):
    row = _queue()
    failed = _result_for(
        row,
        simulation_status="simulation_failed",
        alpha_id="",
        simulation_url="",
        error_message="HTTP 503 service unavailable from platform API",
        raw_result_summary={"success": False},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[failed])

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=False,
        retry_failed=False,
        now_utc=NOW,
    )

    assert run.results[0]["simulation_status"] == "dry_run_submit_planned"


def test_duplicate_queue_id_dedup_works(tmp_path):
    first = _queue(index=1)
    duplicate = _queue(index=2, queue_id=first["queue_id"])
    queue, policy_path, existing = _fixture(tmp_path, rows=[first, duplicate], results=[])

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=False,
        now_utc=NOW,
    )

    assert run.summary["duplicate_queue_ids_detected"] >= 1
    assert run.results[1]["simulation_status"] == "skipped_duplicate_queue_id"


def test_submit_only_writes_progress_url_without_waiting_with_fake_simulator(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[])
    simulator = FakeSimulator()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        submit_only=True,
        max_submit=1,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert len(simulator.submit_calls) == 1
    assert simulator.monitor_calls == []
    assert run.results[0]["simulation_status"] == "submitted_pending_monitor"
    assert run.results[0]["simulation_url"] == "https://progress.test/submitted"
    assert run.results[0]["should_resume_next"] is True
    assert run.summary["new_submissions"] == 1
    state = [record for record in run.state_records if record.queue_id == row["queue_id"]][0]
    assert state.state_classification == state_core.STATE_PENDING_RUNNING_WITH_PROGRESS_URL


def test_submit_only_respects_max_submit(tmp_path):
    rows = [_queue(index=1), _queue(index=2), _queue(index=3)]
    queue, policy_path, existing = _fixture(tmp_path, rows=rows, results=[])
    simulator = FakeSimulator()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        submit_only=True,
        max_items=3,
        max_submit=2,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert len(simulator.submit_calls) == 2
    assert simulator.monitor_calls == []
    assert run.summary["submit_attempts"] == 2
    assert run.summary["planned_submit_queue_ids"] == ["template_lab_queue_000001", "template_lab_queue_000002"]
    assert run.summary["submit_cooldown_seconds"] == 0


def test_submit_only_skips_existing_completed_success(tmp_path):
    rows = [_queue(index=1), _queue(index=2)]
    queue, policy_path, existing = _fixture(tmp_path, rows=rows, results=[_result_for(rows[0])])
    simulator = FakeSimulator()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        submit_only=True,
        skip_existing_success=True,
        max_items=2,
        max_submit=2,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert len(simulator.submit_calls) == 1
    assert run.results[0]["simulation_status"] == "skipped_existing_success_with_metrics"
    assert run.results[1]["simulation_status"] == "submitted_pending_monitor"
    assert run.summary["skipped_existing_successes"] == 1


def test_submit_only_does_not_resubmit_existing_progress_url_when_resume_existing(tmp_path):
    row = _queue()
    pending = _result_for(
        row,
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/pending",
        error_type="submitted_pending_monitor",
        error_message="submitted_progress_url_checkpoint",
        raw_result_summary={"progress_url": "https://progress.test/pending", "retryable": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[pending])
    simulator = FakeSimulator()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        submit_only=True,
        resume_existing=True,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert simulator.submit_calls == []
    assert simulator.monitor_calls == []
    assert run.results[0]["simulation_status"] == "skipped_existing_pending_running_progress_url"
    assert run.summary["skipped_existing_pending_running_progress_url"] == 1


def test_progress_url_checkpoint_is_written_before_monitor(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[])
    out = tmp_path / "checkpoint_results.jsonl"
    state_out = tmp_path / "checkpoint_state.jsonl"
    summary_out = tmp_path / "checkpoint_summary.md"
    simulator = InterruptAfterSubmitSimulator()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        max_submit=1,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
        checkpoint_results_path=out,
        checkpoint_state_path=state_out,
        checkpoint_summary_path=summary_out,
    )

    checkpoint_rows = _read_jsonl(out)
    checkpoint_state = _read_jsonl(state_out)
    assert checkpoint_rows[0]["simulation_status"] == "submitted_pending_monitor"
    assert checkpoint_rows[0]["simulation_url"] == "https://progress.test/submitted"
    assert checkpoint_rows[0]["retryable"] is True
    assert checkpoint_state[0]["state_classification"] == state_core.STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    assert checkpoint_state[0]["should_resume_next"] is True
    assert summary_out.exists()
    summary_text = summary_out.read_text(encoding="utf-8")
    assert "checkpointed progress_url count: 1" in summary_text
    assert "Poll-only after submit-only" in summary_text
    assert run.results[0]["simulation_status"] == "interrupted_with_progress_url"


def test_keyboard_interrupt_during_submit_cooldown_writes_summary_and_preserves_progress_url(tmp_path):
    rows = [_queue(index=1), _queue(index=2)]
    queue, policy_path, existing = _fixture(tmp_path, rows=rows, results=[])
    checkpoint = tmp_path / "checkpoint_results.jsonl"
    checkpoint_state = tmp_path / "checkpoint_state.jsonl"
    checkpoint_summary = tmp_path / "checkpoint_summary.md"
    calls = []

    def fake_submit(**kwargs):
        calls.append(kwargs["base"]["queue_id"])
        return stateful_cli._submitted_pending_monitor_result(
            kwargs["base"],
            "https://progress.test/cooldown-interrupt",
            submitted_at_utc=NOW,
        )

    def interrupting_sleep(seconds):
        raise KeyboardInterrupt()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        submit_only=True,
        max_items=2,
        max_submit=2,
        submit_cooldown_seconds=5,
        isolated_submit_runner=fake_submit,
        sleeper=interrupting_sleep,
        now_utc=NOW,
        checkpoint_results_path=checkpoint,
        checkpoint_state_path=checkpoint_state,
        checkpoint_summary_path=checkpoint_summary,
    )

    assert calls == ["template_lab_queue_000001"]
    assert run.summary["stop_reason"] == "interrupted_during_cooldown"
    assert run.summary["interrupted_during_cooldown"] == 1
    assert _read_jsonl(checkpoint)[0]["simulation_url"] == "https://progress.test/cooldown-interrupt"
    assert _read_jsonl(checkpoint_state)[0]["should_resume_next"] is True
    text = checkpoint_summary.read_text(encoding="utf-8")
    assert "interrupted_during_cooldown" in text
    assert "Poll-only after submit-only" in text


def test_keyboard_interrupt_after_progress_url_is_resume_candidate(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[])
    simulator = InterruptAfterSubmitSimulator()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        max_submit=1,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert run.results[0]["simulation_status"] == "interrupted_with_progress_url"
    assert run.results[0]["error_type"] == "user_interrupt_after_submit"
    assert run.results[0]["simulation_url"] == "https://progress.test/submitted"
    assert run.summary["interrupted_after_submit"] == 1
    assert run.summary["stop_reason"] == "interrupted_with_progress_url"
    state = [record for record in run.state_records if record.queue_id == row["queue_id"]][0]
    assert state.state_classification == state_core.STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    assert state.should_resume_next is True
    assert state.retryable is True


def test_keyboard_interrupt_before_progress_url_is_retryable_without_resume(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[])
    simulator = InterruptBeforeProgressSimulator()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        max_submit=1,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert run.results[0]["simulation_status"] == "interrupted_before_progress_url"
    assert run.results[0]["simulation_url"] == ""
    assert run.results[0]["retryable"] is True
    assert run.summary["interrupted_before_progress_url"] == 1
    state = [record for record in run.state_records if record.queue_id == row["queue_id"]][0]
    assert state.state_classification == state_core.STATE_FAILED_WITHOUT_PROGRESS_URL
    assert state.should_resume_next is False
    assert state.retryable is True


def test_submit_timeout_without_progress_url_is_retryable_lifecycle(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[])
    simulator = SubmitTimeoutSimulator()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        max_submit=1,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert run.results[0]["simulation_status"] == "submit_timeout_without_progress_url"
    assert run.results[0]["error_type"] == "api_submit_timeout"
    assert run.results[0]["retryable"] is True
    assert run.summary["submit_timeouts"] == 1
    state = [record for record in run.state_records if record.queue_id == row["queue_id"]][0]
    assert state.state_classification == state_core.STATE_FAILED_WITHOUT_PROGRESS_URL
    assert state.retryable is True


def test_submit_only_isolated_success_then_hard_timeout_writes_both_rows_and_stops(tmp_path):
    rows = [_queue(index=1), _queue(index=2), _queue(index=3)]
    queue, policy_path, existing = _fixture(tmp_path, rows=rows, results=[])
    checkpoint = tmp_path / "checkpoint_results.jsonl"
    checkpoint_state = tmp_path / "checkpoint_state.jsonl"
    calls = []

    def fake_isolated_submit(**kwargs):
        calls.append(kwargs["base"]["queue_id"])
        if len(calls) == 1:
            return stateful_cli._submitted_pending_monitor_result(
                kwargs["base"],
                "https://progress.test/isolated-success",
                submitted_at_utc=NOW,
            )
        return stateful_cli._submit_hard_timeout_result(kwargs["base"], kwargs["submit_timeout_seconds"])

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        submit_only=True,
        max_items=3,
        max_submit=3,
        submit_timeout_seconds=7,
        isolated_submit_runner=fake_isolated_submit,
        now_utc=NOW,
        checkpoint_results_path=checkpoint,
        checkpoint_state_path=checkpoint_state,
    )

    assert calls == ["template_lab_queue_000001", "template_lab_queue_000002"]
    assert [row["simulation_status"] for row in run.results] == [
        "submitted_pending_monitor",
        "submit_timeout_without_progress_url",
    ]
    assert run.results[1]["error_type"] == "api_submit_hard_timeout"
    assert run.results[1]["error_message"] == "submit_hard_timeout_after_7_seconds"
    assert run.results[1]["should_retry_submit_next"] is True
    assert run.results[1]["should_resume_next"] is False
    checkpoint_rows = _read_jsonl(checkpoint)
    assert [row["queue_id"] for row in checkpoint_rows] == calls
    assert run.summary["submit_success_queue_ids"] == ["template_lab_queue_000001"]
    assert run.summary["submit_timeout_queue_ids"] == ["template_lab_queue_000002"]
    assert run.summary["submit_hard_timeouts"] == 1
    assert run.summary["stop_reason"] == "api_submit_hard_timeout"


def test_continue_on_submit_timeout_keeps_partial_batch_moving(tmp_path):
    rows = [_queue(index=1), _queue(index=2), _queue(index=3)]
    queue, policy_path, existing = _fixture(tmp_path, rows=rows, results=[])
    calls = []

    def fake_isolated_submit(**kwargs):
        calls.append(kwargs["base"]["queue_id"])
        if len(calls) == 2:
            return stateful_cli._submit_hard_timeout_result(kwargs["base"], kwargs["submit_timeout_seconds"])
        return stateful_cli._submitted_pending_monitor_result(
            kwargs["base"],
            f"https://progress.test/{len(calls)}",
            submitted_at_utc=NOW,
        )

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        submit_only=True,
        max_items=3,
        max_submit=3,
        submit_timeout_seconds=7,
        continue_on_submit_timeout=True,
        isolated_submit_runner=fake_isolated_submit,
        now_utc=NOW,
    )

    assert calls == ["template_lab_queue_000001", "template_lab_queue_000002", "template_lab_queue_000003"]
    assert run.summary["submit_hard_timeouts"] == 1
    assert run.summary["submit_successes_with_progress_url"] == 2


def test_isolated_submit_keyboard_interrupt_before_progress_url_is_recorded(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[])

    def fake_isolated_submit(**kwargs):
        raise KeyboardInterrupt()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        submit_only=True,
        max_submit=1,
        isolated_submit_runner=fake_isolated_submit,
        now_utc=NOW,
    )

    assert run.results[0]["simulation_status"] == "interrupted_before_progress_url"
    assert run.results[0]["should_retry_submit_next"] is True
    assert run.summary["interrupted_before_progress_url"] == 1


def test_submit_worker_hard_timeout_kills_subprocess(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    assert proc.poll() is None
    stateful_cli._kill_submit_worker(proc)
    assert proc.poll() is not None


def test_malformed_submit_without_progress_url_is_retryable_lifecycle(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[])
    simulator = NoProgressSimulator()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        max_submit=1,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert run.results[0]["simulation_status"] == "submit_failed_without_progress_url"
    assert run.results[0]["error_type"] == "submit_failed_without_progress_url"
    assert run.results[0]["retryable"] is True
    assert run.summary["submit_failures_without_progress_url"] == 1


def test_poll_only_defaults_to_poll_once_and_does_not_long_monitor(tmp_path):
    row = _queue()
    timeout = _result_for(
        row,
        simulation_status="simulation_failed",
        alpha_id="",
        simulation_url="https://progress.test/timeout",
        error_message="simulation_runtime_timeout",
        raw_result_summary={"success": False, "progress_url": "https://progress.test/timeout", "stale_progress_warning": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[timeout])
    simulator = PollOnceSimulator(
        {
            "status": "COMPLETE",
            "alpha": "alpha_polled",
            "is": {"sharpe": 0.8, "fitness": 0.4, "returns": 0.02, "turnover": 0.1, "drawdown": 0.03},
        }
    )

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        poll_only=True,
        max_poll=1,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert simulator.submit_calls == []
    assert simulator.monitor_calls == []
    assert len(simulator.poll_once_calls) == 1
    assert run.results[0]["simulation_status"] == "simulation_succeeded"
    assert run.summary["poll_attempts"] == 1
    assert run.summary["completed_successes"] == 1


def test_poll_once_complete_becomes_simulation_succeeded_without_long_monitor(tmp_path):
    row = _queue()
    pending = _result_for(
        row,
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/complete",
        raw_result_summary={"progress_url": "https://progress.test/complete", "retryable": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[pending])
    simulator = PollOnceSimulator(
        {
            "status": "COMPLETE",
            "alpha": "alpha_poll_once",
            "is": {"sharpe": 1.4, "fitness": 1.1, "turnover": 0.2, "returns": 0.03, "drawdown": 0.02},
        }
    )

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        poll_only=True,
        poll_once=True,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert simulator.submit_calls == []
    assert simulator.monitor_calls == []
    assert len(simulator.poll_once_calls) == 1
    assert run.results[0]["simulation_status"] == "simulation_succeeded"
    assert run.results[0]["alpha_id"] == "alpha_poll_once"
    assert run.results[0]["sharpe"] == 1.4


def test_poll_once_complete_fetches_alpha_details_when_metrics_missing(tmp_path):
    row = _queue(
        balanced_rank=2,
        balanced_priority_score=9.5,
        economic_theme="profitability",
        field_family="actual_value_fundamental",
        control_group_tag="balanced",
        preflight_status="safe_to_simulate",
    )
    pending = _result_for(
        row,
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/detail",
        raw_result_summary={"progress_url": "https://progress.test/detail", "retryable": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[pending])
    simulator = PollOnceSimulator(
        {"status": "COMPLETE", "alpha": "alpha_detail"},
        alpha_details={
            "alpha_detail": {
                "id": "alpha_detail",
                "is": {
                    "sharpe": 1.2,
                    "fitness": 0.7,
                    "returns": 0.04,
                    "turnover": 0.18,
                    "drawdown": 0.03,
                    "margin": 0.002,
                    "longCount": 123,
                    "shortCount": 118,
                },
                "checks": [{"name": "LOW_SHARPE", "result": "PASS"}],
            }
        },
    )

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        poll_only=True,
        poll_once=True,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    result = run.results[0]
    assert simulator.alpha_detail_calls == ["alpha_detail"]
    assert result["simulation_status"] == "simulation_succeeded"
    assert result["sharpe"] == 1.2
    assert result["fitness"] == 0.7
    assert result["long_count"] == 123
    assert result["short_count"] == 118
    assert result["checks"][0]["result"] == "PASS"
    assert result["balanced_rank"] == 2
    assert result["balanced_priority_score"] == 9.5
    assert result["economic_theme"] == "profitability"
    assert result["field_family"] == "actual_value_fundamental"
    assert result["control_group_tag"] == "balanced"
    assert result["preflight_status"] == "safe_to_simulate"
    assert run.summary["alpha_details_fetched_count"] == 1
    assert run.summary["completed_missing_metrics_count"] == 0


def test_poll_once_complete_missing_alpha_details_is_retryable_lifecycle(tmp_path):
    row = _queue()
    pending = _result_for(
        row,
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/missing-detail",
        raw_result_summary={"progress_url": "https://progress.test/missing-detail", "retryable": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[pending])
    simulator = PollOnceSimulator({"status": "COMPLETE", "alpha": "alpha_missing"}, alpha_details=None)

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        poll_only=True,
        poll_once=True,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert simulator.alpha_detail_calls == ["alpha_missing"]
    assert run.results[0]["simulation_status"] == "simulation_completed_missing_metrics"
    assert run.results[0]["alpha_id"] == "alpha_missing"
    assert run.results[0]["retryable"] is True
    assert run.results[0]["should_fetch_alpha_details_next"] is True
    assert run.results[0]["error_type"] == "alpha_details_missing"
    assert run.summary["alpha_details_missing_count"] == 1
    assert run.summary["completed_missing_metrics_count"] == 1


def test_fetch_missing_alpha_details_enriches_existing_row_without_submit_or_poll(tmp_path):
    row = _queue(
        balanced_rank=7,
        balanced_priority_score=8.1,
        economic_theme="valuation",
        field_family="actual_value_fundamental",
        control_group_tag="balanced",
        preflight_status="safe_to_simulate",
    )
    existing_row = _result_for(
        row,
        alpha_id="alpha_existing",
        sharpe=None,
        fitness=None,
        returns=None,
        turnover=None,
        drawdown=None,
        margin=None,
        long_count=None,
        short_count=None,
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[existing_row])
    simulator = PollOnceSimulator(
        {"status": "SHOULD_NOT_POLL"},
        alpha_details={"alpha_existing": {"is": {"sharpe": 1.05, "fitness": 0.66, "returns": 0.03, "turnover": 0.2, "drawdown": 0.04}}},
    )

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        fetch_missing_alpha_details=True,
        max_poll=1,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert simulator.submit_calls == []
    assert simulator.poll_once_calls == []
    assert simulator.alpha_detail_calls == ["alpha_existing"]
    assert run.results[0]["simulation_status"] == "simulation_succeeded"
    assert run.results[0]["sharpe"] == 1.05
    assert run.results[0]["fitness"] == 0.66
    assert run.results[0]["balanced_rank"] == 7
    assert run.summary["fetch_missing_alpha_details_candidates"] == [row["queue_id"]]


def test_completed_alpha_missing_metrics_plans_detail_fetch_not_submit_or_poll(tmp_path):
    rows = [_queue(index=110), _queue(index=126)]
    existing_row = _result_for(
        rows[0],
        alpha_id="N1AmK96L",
        sharpe=None,
        fitness=None,
        returns=None,
        turnover=None,
        drawdown=None,
        margin=None,
        long_count=None,
        short_count=None,
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=rows, results=[existing_row])

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=False,
        submit_only=True,
        max_items=2,
        max_submit=2,
        now_utc=NOW,
    )

    assert "template_lab_queue_000110" not in run.summary["planned_submit_queue_ids"]
    assert run.summary["planned_submit_queue_ids"] == ["template_lab_queue_000126"]
    assert run.summary["planned_poll_queue_ids"] == []
    assert run.summary["planned_fetch_missing_alpha_details_queue_ids"] == ["template_lab_queue_000110"]
    assert run.summary["planned_fetch_missing_alpha_details_alpha_ids"] == ["N1AmK96L"]
    assert run.summary["skipped_resubmit_completed_alpha_rows"] == 1
    assert run.results[0]["should_retry_submit_next"] is False
    assert run.results[0]["should_fetch_alpha_details_next"] is True


def test_poll_once_running_remains_resumable_without_long_monitor(tmp_path):
    row = _queue()
    pending = _result_for(
        row,
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/running",
        raw_result_summary={"progress_url": "https://progress.test/running", "retryable": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[pending])
    simulator = PollOnceSimulator({"status": "RUNNING", "progress": 35.0})

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        poll_only=True,
        poll_once=True,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert simulator.submit_calls == []
    assert simulator.monitor_calls == []
    assert run.results[0]["simulation_status"] == "poll_once_running"
    assert run.results[0]["retryable"] is True
    assert run.results[0]["should_resume_next"] is True
    assert run.summary["poll_mode"] == "poll_once"
    assert run.summary["still_running"] == 1


def test_poll_once_pending_remains_lifecycle_neutral(tmp_path):
    row = _queue()
    pending = _result_for(
        row,
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/pending",
        raw_result_summary={"progress_url": "https://progress.test/pending", "retryable": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[pending])
    simulator = PollOnceSimulator({"status": "PENDING", "progress": 10.0})

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        poll_only=True,
        poll_once=True,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert simulator.monitor_calls == []
    assert run.results[0]["simulation_status"] == "poll_once_pending"
    assert run.results[0]["retryable"] is True
    assert run.summary["still_running"] == 1


def test_poll_once_api_error_keeps_alpha_empty_for_duplicate_expression_pending(tmp_path):
    expression = "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))"
    pending_row = _queue(index=302, candidate_id="tlab_candidate_302", expression=expression)
    success_row = _queue(index=357, candidate_id="tlab_candidate_357", expression=expression)
    pending = _result_for(
        pending_row,
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://api.worldquantbrain.com/simulations/1DdihJeu15fK8NhouNiZEVf",
        raw_result_summary={"progress_url": "https://api.worldquantbrain.com/simulations/1DdihJeu15fK8NhouNiZEVf", "retryable": True},
    )
    success = _result_for(success_row, alpha_id="d5dL53XJ", sharpe=0.42, fitness=0.1, returns=0.0867, turnover=1.6506, drawdown=0.6818)
    queue, policy_path, existing = _fixture(tmp_path, rows=[pending_row, success_row], results=[success, pending])
    simulator = PollOnceSimulator({"http_status": 503, "status": "ERROR"})

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        poll_only=True,
        poll_once=True,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    row = next(item for item in run.results if item["queue_id"] == "template_lab_queue_000302")
    assert row["simulation_status"] == "poll_once_api_error"
    assert row["alpha_id"] == ""
    assert row["simulation_url"] == "https://api.worldquantbrain.com/simulations/1DdihJeu15fK8NhouNiZEVf"


def test_long_poll_remains_explicit_for_poll_only(tmp_path):
    row = _queue()
    pending = _result_for(
        row,
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/long",
        raw_result_summary={"progress_url": "https://progress.test/long", "retryable": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[pending])
    simulator = FakeSimulator()

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        poll_only=True,
        long_poll=True,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert len(simulator.monitor_calls) == 1
    assert run.summary["poll_mode"] == "long_poll"


def test_poll_only_polls_submitted_pending_monitor_and_does_not_submit(tmp_path):
    row = _queue()
    pending = _result_for(
        row,
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/pending",
        error_type="submitted_pending_monitor",
        error_message="submitted_progress_url_checkpoint",
        raw_result_summary={"progress_url": "https://progress.test/pending", "retryable": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[pending])
    simulator = PollOnceSimulator({"status": "COMPLETE", "alpha": "alpha_polled", "is": {"sharpe": 0.9, "fitness": 0.5, "returns": 0.02, "turnover": 0.2, "drawdown": 0.04}})

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        poll_only=True,
        max_poll=1,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert simulator.submit_calls == []
    assert simulator.monitor_calls == []
    assert len(simulator.poll_once_calls) == 1
    assert run.results[0]["simulation_status"] == "simulation_succeeded"


def test_poll_only_still_running_remains_retryable_resumable(tmp_path):
    row = _queue()
    pending = _result_for(
        row,
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/running",
        error_type="submitted_pending_monitor",
        error_message="submitted_progress_url_checkpoint",
        raw_result_summary={"progress_url": "https://progress.test/running", "retryable": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[pending])
    simulator = PollOnceSimulator({"status": "RUNNING", "progress": 35.0})

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=True,
        poll_only=True,
        max_poll=1,
        simulator_factory=lambda: simulator,
        now_utc=NOW,
    )

    assert simulator.submit_calls == []
    assert simulator.monitor_calls == []
    assert run.results[0]["simulation_status"] == "poll_once_running"
    assert run.results[0]["retryable"] is True
    state = [record for record in run.state_records if record.queue_id == row["queue_id"]][0]
    assert state.should_resume_next is True
    assert state.retryable is True
    assert run.summary["still_running"] == 1


def test_dry_run_shows_planned_submit_and_poll_queue_ids(tmp_path):
    rows = [_queue(index=1), _queue(index=2), _queue(index=3)]
    pending = _result_for(
        rows[0],
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/pending",
        error_type="submitted_pending_monitor",
        error_message="submitted_progress_url_checkpoint",
        raw_result_summary={"progress_url": "https://progress.test/pending", "retryable": True},
    )
    queue, policy_path, existing = _fixture(tmp_path, rows=rows, results=[pending])

    poll_run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=False,
        poll_only=True,
        max_items=3,
        max_poll=1,
        now_utc=NOW,
    )
    submit_run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=False,
        submit_only=True,
        max_items=3,
        max_submit=2,
        now_utc=NOW,
    )

    assert poll_run.summary["planned_poll_queue_ids"] == ["template_lab_queue_000001"]
    assert poll_run.summary["planned_submit_queue_ids"] == []
    assert submit_run.summary["planned_submit_queue_ids"] == ["template_lab_queue_000002", "template_lab_queue_000003"]
    assert submit_run.summary["planned_poll_queue_ids"] == []


def test_cli_writes_sidecar_outputs_dry_run(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[_result_for(row)])
    out = tmp_path / "out.jsonl"
    summary_out = tmp_path / "summary.md"
    state_out = tmp_path / "state.jsonl"
    state_summary = tmp_path / "state.md"
    command = [
        sys.executable,
        "generation_two/tools/run_template_lab_simulation_stateful.py",
        "--queue",
        str(queue),
        "--policy",
        str(policy_path),
        "--existing-results-glob",
        str(existing),
        "--out",
        str(out),
        "--summary-out",
        str(summary_out),
        "--state-out",
        str(state_out),
        "--state-summary-out",
        str(state_summary),
        "--max-items",
        "1",
        "--dry-run",
        "--skip-existing-success",
        "--resume-existing",
    ]

    completed = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Mode: dry_run" in completed.stdout
    assert out.exists()
    assert summary_out.exists()
    assert state_out.exists()
    assert state_summary.exists()
    assert _read_jsonl(out)[0]["simulation_status"] == "skipped_existing_success_with_metrics"
    assert "Warning: no Submit Alpha endpoint" in summary_out.read_text(encoding="utf-8")


def test_renderers_and_writers_are_deterministic(tmp_path):
    row = _queue()
    queue, policy_path, existing = _fixture(tmp_path, rows=[row], results=[_result_for(row)])
    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy_path,
        existing_results_glob=str(existing),
        execute=False,
        now_utc=NOW,
    )
    out = tmp_path / "results.jsonl"
    summary = tmp_path / "summary.md"
    state_summary = tmp_path / "state.md"

    write_jsonl(out, run.results)
    write_text(summary, render_markdown_summary(run.summary))
    write_text(state_summary, render_state_summary(run.state_records, run.summary))

    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0])["submitted_alpha"] is False
    assert "Submit Alpha: disabled" in summary.read_text(encoding="utf-8")
    assert "should_skip_next" in state_summary.read_text(encoding="utf-8")


def test_no_worldquant_api_gui_templategenerator_ollama_openai_imports():
    sources = [
        inspect.getsource(state_core),
        Path(stateful_cli.__file__).read_text(encoding="utf-8"),
    ]
    for source in sources:
        import_lines = [line for line in source.splitlines() if line.lstrip().startswith("import ") or line.lstrip().startswith("from ")]
        imports = "\n".join(import_lines).lower()
        assert "templategenerator" not in imports
        assert "template_generator" not in imports
        assert "ollama" not in imports
        assert "openai" not in imports
        assert "gui" not in imports
        assert "sqlite3" not in imports


def test_no_submit_alpha_endpoint_string():
    sources = [
        inspect.getsource(state_core),
        Path(stateful_cli.__file__).read_text(encoding="utf-8"),
    ]
    forbidden = ["/submit_alpha", "/submit-alpha", "submitAlpha", "submit_alpha("]
    for source in sources:
        for token in forbidden:
            assert token not in source
