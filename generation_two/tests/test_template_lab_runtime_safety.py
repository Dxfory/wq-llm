import json
import os
import subprocess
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
from template_lab_runtime_safety import (  # noqa: E402
    LIVE_UNLOCK_VALUE,
    RuntimeSafetyError,
    assert_poll_allowed,
    assert_submit_allowed,
    assert_submit_alpha_allowed,
    assert_worldquant_api_allowed,
    build_safety_status,
)


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return path


def _runtime_mode(tmp_path: Path, **overrides) -> Path:
    payload = {
        "schema_version": "p11_v1",
        "mode": "development_no_simulation",
        "allow_worldquant_api": False,
        "allow_simulation_submit": False,
        "allow_simulation_poll": False,
        "allow_submit_alpha": False,
        "requires_explicit_live_unlock": True,
    }
    payload.update(overrides)
    return _write_json(tmp_path / "runtime.json", payload)


def _queue(tmp_path: Path) -> tuple[Path, Path, Path]:
    queue = tmp_path / "queue.jsonl"
    policy = tmp_path / "policy.json"
    results = tmp_path / "results.jsonl"
    _write_jsonl(
        queue,
        [
            {
                "queue_id": "template_lab_next_batch_0010_000001",
                "candidate_id": "p11_candidate",
                "template_id": "tpl_p11",
                "expression": "rank(ts_mean(close,10))",
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SECTOR"},
                "auto_submit_allowed": False,
                "submitted_alpha": False,
            }
        ],
    )
    _write_json(
        policy,
        {
            "policy_status": "controlled_simulation",
            "auto_submit_allowed": False,
            "max_concurrent_simulations": 1,
            "max_batch_size": 5,
        },
    )
    _write_jsonl(results, [])
    return queue, policy, results


def test_default_mode_blocks_submit_poll_worldquant_and_submit_alpha(tmp_path):
    runtime = _runtime_mode(tmp_path)

    for assertion in (assert_submit_allowed, assert_poll_allowed, assert_worldquant_api_allowed, assert_submit_alpha_allowed):
        try:
            assertion(runtime_mode_path=runtime)
        except RuntimeSafetyError as exc:
            assert "Blocked by P11 runtime safety lock" in str(exc)
            assert "development_no_simulation" in str(exc)
        else:
            raise AssertionError("default runtime mode must block live actions")


def test_dry_run_planning_is_allowed(tmp_path):
    queue, policy, results = _queue(tmp_path)
    runtime = _runtime_mode(tmp_path)

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy,
        existing_results_glob=results,
        execute=False,
        submit_only=True,
        runtime_mode_path=runtime,
    )

    assert run.summary["mode"] == "dry_run_submit_only"
    assert run.summary["planned_submit_queue_ids"] == ["template_lab_next_batch_0010_000001"]
    assert run.summary["submit_attempts"] == 0


def test_execute_submit_fails_before_client_initialization(tmp_path):
    queue, policy, results = _queue(tmp_path)
    runtime = _runtime_mode(tmp_path)

    def fail_factory():
        raise AssertionError("simulator factory must not be initialized under P11 lock")

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy,
        existing_results_glob=results,
        execute=True,
        submit_only=True,
        runtime_mode_path=runtime,
        simulator_factory=fail_factory,
    )

    assert run.summary["stop_reason"] == "p11_runtime_safety_lock"
    assert run.summary["submit_attempts"] == 0


def test_execute_poll_fails_before_client_initialization(tmp_path):
    queue, policy, results = _queue(tmp_path)
    runtime = _runtime_mode(tmp_path)

    def fail_factory():
        raise AssertionError("simulator factory must not be initialized under P11 lock")

    run = run_template_lab_simulation_stateful(
        queue_path=queue,
        policy_path=policy,
        existing_results_glob=results,
        execute=True,
        poll_only=True,
        runtime_mode_path=runtime,
        simulator_factory=fail_factory,
    )

    assert run.summary["stop_reason"] == "p11_runtime_safety_lock"
    assert run.summary["poll_attempts"] == 0


def test_override_requires_cli_flag_and_environment_variable(tmp_path):
    runtime = _runtime_mode(
        tmp_path,
        mode="live_simulation_unlocked",
        allow_worldquant_api=True,
        allow_simulation_submit=True,
        allow_simulation_poll=True,
    )

    assert build_safety_status(runtime_mode_path=runtime, allow_live_simulation=False, environ={})["submit_allowed"] is False
    assert build_safety_status(
        runtime_mode_path=runtime,
        allow_live_simulation=True,
        environ={},
    )["submit_allowed"] is False
    assert build_safety_status(
        runtime_mode_path=runtime,
        allow_live_simulation=False,
        environ={"WQ_ALLOW_LIVE_SIMULATION": LIVE_UNLOCK_VALUE},
    )["submit_allowed"] is False
    assert build_safety_status(
        runtime_mode_path=runtime,
        allow_live_simulation=True,
        environ={"WQ_ALLOW_LIVE_SIMULATION": LIVE_UNLOCK_VALUE},
    )["submit_allowed"] is True


def test_batch_cycle_execute_submit_is_blocked_without_runner_call(tmp_path):
    queue, policy, results = _queue(tmp_path)
    runtime = _runtime_mode(tmp_path)

    def fail_runner(**kwargs):
        raise AssertionError("batch cycle must block before stateful runner")

    summary = run_template_lab_batch_cycle(
        chunk_id="p11",
        queue=queue,
        policy=policy,
        existing_results_glob=str(results),
        results_dir=tmp_path / "results",
        reports_dir=tmp_path / "reports",
        execute_submit=True,
        runtime_mode_path=runtime,
        stateful_runner=fail_runner,
    )

    assert summary["stop_reason"] == "p11_runtime_safety_lock"
    assert summary["worldquant_api_called_by_orchestrator"] is False


def test_batch_cycle_execute_poll_is_blocked_without_runner_call(tmp_path):
    queue, policy, results = _queue(tmp_path)
    runtime = _runtime_mode(tmp_path)

    def fail_runner(**kwargs):
        raise AssertionError("batch cycle must block before stateful runner")

    summary = run_template_lab_batch_cycle(
        chunk_id="p11",
        queue=queue,
        policy=policy,
        existing_results_glob=str(results),
        results_dir=tmp_path / "results",
        reports_dir=tmp_path / "reports",
        execute_poll=True,
        runtime_mode_path=runtime,
        stateful_runner=fail_runner,
    )

    assert summary["stop_reason"] == "p11_runtime_safety_lock"


def test_inspect_runtime_safety_cli_reports_default_lock():
    completed = subprocess.run(
        [sys.executable, "generation_two/tools/inspect_template_lab_runtime_safety.py", "--verbose"],
        cwd=str(ROOT),
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert completed.returncode == 0
    assert "Runtime mode: development_no_simulation" in completed.stdout
    assert "Submit allowed: False" in completed.stdout
    assert "WorldQuant API allowed: False" in completed.stdout


def test_stateful_cli_execute_submit_returns_lock_failure_before_auth(tmp_path):
    queue, policy, results = _queue(tmp_path)
    runtime = _runtime_mode(tmp_path)
    completed = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/run_template_lab_simulation_stateful.py",
            "--queue",
            str(queue),
            "--policy",
            str(policy),
            "--existing-results-glob",
            str(results),
            "--execute",
            "--submit-only",
            "--runtime-mode",
            str(runtime),
        ],
        cwd=str(ROOT),
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        env={**os.environ, "WQ_ALLOW_LIVE_SIMULATION": ""},
    )

    assert completed.returncode == 2
    assert "P11 runtime safety lock: blocked" in completed.stdout
    assert "Submit Alpha: disabled" in completed.stdout
