import json
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

from generation_two.tools.run_controlled_simulation_queue import (
    HeadlessBrainClient,
    _load_worldquant_credentials,
    _result_from_simulation,
    map_simulation_settings,
    map_region_config,
    map_region_configs_for_simulator,
    render_markdown_summary,
    run_controlled_simulation_queue,
    validate_expression,
    write_jsonl,
    write_text,
)


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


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


def _row(index=1, **overrides):
    payload = {
        "queue_id": f"controlled_simulation_queue_{index:04d}",
        "expression": f"ts_rank(field_{index}, 20)",
        "source_alpha_id": f"alpha_{index}",
        "safe_queue_id": f"safe_{index}",
        "settings": {
            "language": "Fast Expression",
            "instrument_type": "Equity",
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SECTOR",
            "decay": 0,
            "pasteurization": "On",
            "truncation": 0.08,
        },
        "auto_submit_allowed": False,
    }
    payload.update(overrides)
    return payload


def _fixture(tmp_path, rows=None, policy=None):
    queue = tmp_path / "controlled_simulation_queue.jsonl"
    policy_path = tmp_path / "controlled_simulation_policy.json"
    _write_jsonl(queue, rows if rows is not None else [_row()])
    _write_json(policy_path, policy if policy is not None else _policy())
    return queue, policy_path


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
    def __init__(self, result=None):
        self.region_configs = {}
        self.submit_calls = []
        self.monitor_calls = []
        self.result = result or FakeSimulationResult(
            success=True,
            alpha_id="alpha_sim_1",
            sharpe=1.2,
            fitness=0.8,
            returns=0.04,
            turnover=0.3,
            drawdown=0.02,
            margin=0.001,
            longCount=100,
            shortCount=95,
        )

    def submit_simulation(self, expression, region, settings):
        self.submit_calls.append((expression, region, settings))
        return "https://progress.test/1"

    def monitor_simulation(self, progress_url, expression, region, settings, **kwargs):
        self.monitor_calls.append((progress_url, expression, region, settings))
        return self.result


class FakeBrainResponse:
    def __init__(self, status_code=200, payload=None, headers=None, text=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}
        self.text = text if text is not None else json.dumps(self._payload)

    def json(self):
        return self._payload


class FakeBrainSession:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []
        self.headers = {}

    def post(self, url, **kwargs):
        self.calls.append(("POST", url, kwargs))
        if self.responses:
            return self.responses.pop(0)
        return FakeBrainResponse(201, headers={"X-WQB-Session-Token": "token"})

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        if self.responses:
            return self.responses.pop(0)
        return FakeBrainResponse(200)


def test_dry_run_makes_no_worldquant_call(tmp_path):
    queue, policy = _fixture(tmp_path)

    def fail_factory():
        raise AssertionError("dry-run must not create simulator")

    results, summary = run_controlled_simulation_queue(
        queue_path=queue,
        policy_path=policy,
        execute=False,
        simulator_factory=fail_factory,
        seed=42,
    )

    assert summary["mode"] == "dry_run"
    assert summary["planned"] == 1
    assert summary["executed"] == 0
    assert results[0]["simulation_status"] == "dry_run_planned"
    assert results[0]["submitted_alpha"] is False
    assert results[0]["auto_submit_allowed"] is False


def test_execution_refuses_if_policy_auto_submit_allowed_true(tmp_path):
    queue, policy = _fixture(tmp_path, policy=_policy(auto_submit_allowed=True))
    called = False

    def factory():
        nonlocal called
        called = True
        return FakeSimulator()

    results, summary = run_controlled_simulation_queue(
        queue_path=queue,
        policy_path=policy,
        execute=True,
        simulator_factory=factory,
        seed=42,
    )

    assert results == []
    assert called is False
    assert summary["executed"] == 0
    assert summary["safety_refusals"]["policy_auto_submit_allowed_true"] == 1
    assert summary["stop_reason"] == "execution_refused_by_policy"


def test_forbidden_expression_blocked(tmp_path):
    queue, policy = _fixture(tmp_path, rows=[_row(expression="quantile(close)")])

    results, summary = run_controlled_simulation_queue(queue_path=queue, policy_path=policy, seed=42)

    assert results[0]["simulation_status"] == "skipped_safety_block"
    assert "hard_block:quantile" in results[0]["error_message"]
    assert summary["blocked_reasons"]["hard_block:quantile"] == 1
    assert summary["planned"] == 0


def test_malformed_expression_blocked(tmp_path):
    queue, policy = _fixture(tmp_path, rows=[_row(expression="ts_rank(close")])

    results, summary = run_controlled_simulation_queue(queue_path=queue, policy_path=policy, seed=42)

    assert results[0]["simulation_status"] == "skipped_safety_block"
    assert "malformed_parentheses" in results[0]["error_message"]
    assert summary["blocked_reasons"]["malformed_parentheses"] == 1


def test_max_batch_enforced(tmp_path):
    rows = [_row(index=index) for index in range(1, 5)]
    queue, policy = _fixture(tmp_path, rows=rows, policy=_policy(max_batch_size=2))

    results, summary = run_controlled_simulation_queue(queue_path=queue, policy_path=policy, seed=42)

    planned = [record for record in results if record["simulation_status"] == "dry_run_planned"]
    skipped = [record for record in results if record["simulation_status"] == "skipped_max_batch_size"]
    assert len(planned) == 2
    assert len(skipped) == 2
    assert summary["planned"] == 2
    assert summary["blocked_reasons"]["not_selected_due_to_max_batch_size"] == 2


def test_max_concurrency_policy_enforced_for_execute(tmp_path):
    queue, policy = _fixture(tmp_path, policy=_policy(max_concurrent_simulations=3))

    results, summary = run_controlled_simulation_queue(
        queue_path=queue,
        policy_path=policy,
        execute=True,
        simulator_factory=lambda: (_ for _ in ()).throw(AssertionError("must not execute")),
        seed=42,
    )

    assert results == []
    assert summary["executed"] == 0
    assert summary["safety_refusals"]["max_concurrent_simulations_above_2"] == 1


def test_execute_records_simulator_initialization_failure(tmp_path):
    queue, policy = _fixture(tmp_path)

    results, summary = run_controlled_simulation_queue(
        queue_path=queue,
        policy_path=policy,
        execute=True,
        simulator_factory=lambda: (_ for _ in ()).throw(RuntimeError("network unavailable")),
        seed=42,
    )

    assert summary["executed"] == 0
    assert summary["failed"] == 1
    assert summary["stop_reason"] == "simulator_initialization_failed"
    assert results[0]["simulation_status"] == "simulation_failed"
    assert "simulator_initialization_failed" in results[0]["error_message"]
    assert results[0]["submitted_alpha"] is False


def test_execute_uses_simulator_tester_core_shape_only(tmp_path):
    queue, policy = _fixture(tmp_path)
    simulator = FakeSimulator()

    results, summary = run_controlled_simulation_queue(
        queue_path=queue,
        policy_path=policy,
        execute=True,
        simulator_factory=lambda: simulator,
        seed=42,
    )

    assert len(simulator.submit_calls) == 1
    assert len(simulator.monitor_calls) == 1
    assert summary["executed"] == 1
    assert summary["succeeded"] == 1
    assert results[0]["simulation_status"] == "simulation_succeeded"
    assert results[0]["alpha_id"] == "alpha_sim_1"
    assert results[0]["submitted_alpha"] is False
    region_config = simulator.region_configs["USA"]
    assert region_config.region == "USA"
    assert region_config.universe == "TOP3000"
    assert not hasattr(region_config, "default_universe")


def test_result_from_simulation_preserves_simulation_url_and_http_summary():
    result = FakeSimulationResult(
        success=False,
        error_message="simulation_runtime_timeout; last_http_status=503",
        error_classification="simulation_runtime_timeout",
        simulation_url="https://progress.test/timeout",
        raw_data=json.dumps(
            {
                "progress_url": "https://progress.test/timeout",
                "last_http_status": 503,
                "last_response_text": "service unavailable",
            }
        ),
    )

    row = _result_from_simulation({"queue_id": "q1"}, result)

    assert row["simulation_url"] == "https://progress.test/timeout"
    assert row["raw_result_summary"]["last_http_status"] == 503
    assert row["raw_result_summary"]["last_response_text"] == "service unavailable"


def test_result_jsonl_and_markdown_summary_written(tmp_path):
    queue, policy = _fixture(tmp_path)
    out = tmp_path / "controlled_simulation_results.jsonl"
    summary_out = tmp_path / "controlled_simulation_run_summary.md"

    results, summary = run_controlled_simulation_queue(queue_path=queue, policy_path=policy, seed=42)
    write_jsonl(out, results)
    write_text(summary_out, render_markdown_summary(summary))

    decoded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    markdown = summary_out.read_text(encoding="utf-8")
    assert decoded == results
    assert "# Controlled Simulation Run Summary" in markdown
    assert "mode: dry_run" in markdown
    assert "Warning: no Submit Alpha endpoint" in markdown


def test_settings_map_to_simulation_settings():
    settings = map_simulation_settings(_row()["settings"])

    assert settings.language == "FASTEXPR"
    assert settings.instrumentType == "EQUITY"
    assert settings.pasteurization == "ON"
    assert settings.region == "USA"
    assert settings.universe == "TOP3000"
    assert settings.delay == 1
    assert settings.decay == 0
    assert settings.neutralization == "SECTOR"
    assert settings.truncation == 0.08


def test_queue_settings_map_to_region_config_shape_expected_by_simulator():
    settings = map_simulation_settings(_row()["settings"])
    region_config = map_region_config(settings)

    assert region_config.region == "USA"
    assert region_config.universe == "TOP3000"
    assert region_config.delay == 1
    assert region_config.neutralization == "SECTOR"


def test_region_configs_for_simulator_contains_usa_top3000():
    region_configs = map_region_configs_for_simulator([_row()["settings"]])

    assert sorted(region_configs) == ["USA"]
    assert region_configs["USA"].universe == "TOP3000"


def test_execute_region_adapter_prevents_universe_attribute_error(tmp_path):
    queue, policy = _fixture(tmp_path)
    simulator = FakeSimulator()

    results, summary = run_controlled_simulation_queue(
        queue_path=queue,
        policy_path=policy,
        execute=True,
        simulator_factory=lambda: simulator,
        seed=42,
    )

    assert summary["succeeded"] == 1
    assert results[0]["simulation_status"] == "simulation_succeeded"
    assert simulator.region_configs["USA"].universe == "TOP3000"


def test_load_worldquant_credentials_accepts_line_separated_file(tmp_path):
    credential_path = tmp_path / "credential.txt"
    credential_path.write_text("user@example.test\nsecret-password\n", encoding="utf-8")

    assert _load_worldquant_credentials(credential_path) == ["user@example.test", "secret-password"]


def test_headless_brain_client_auth_and_request_timeouts(tmp_path, monkeypatch):
    credential_path = tmp_path / "credential.txt"
    credential_path.write_text(json.dumps(["user@example.test", "secret-password"]), encoding="utf-8")
    session = FakeBrainSession()

    import requests

    monkeypatch.setattr(requests, "Session", lambda: session)
    client = HeadlessBrainClient(credentials_path=credential_path, http_timeout=12)

    client.setup_auth()
    response = client.make_api_request("GET", "https://api.worldquantbrain.com/simulations/1")

    assert response.status_code == 200
    assert client.template_validator is None
    assert session.calls[0][0] == "POST"
    assert session.calls[0][2]["timeout"] == 30
    assert session.calls[1][0] == "GET"
    assert session.calls[1][2]["timeout"] == 12


def test_headless_brain_client_401_reauth_retries(tmp_path, monkeypatch):
    credential_path = tmp_path / "credential.txt"
    credential_path.write_text(json.dumps(["user@example.test", "secret-password"]), encoding="utf-8")
    session = FakeBrainSession(
        [
            FakeBrainResponse(201, headers={"X-WQB-Session-Token": "token1"}),
            FakeBrainResponse(401, {"message": "expired"}),
            FakeBrainResponse(201, headers={"X-WQB-Session-Token": "token2"}),
            FakeBrainResponse(200, {"ok": True}),
        ]
    )

    import requests

    monkeypatch.setattr(requests, "Session", lambda: session)
    client = HeadlessBrainClient(credentials_path=credential_path, http_timeout=15)
    client.setup_auth()

    response = client.make_api_request("GET", "https://api.worldquantbrain.com/simulations/1")

    assert response.status_code == 200
    assert [call[0] for call in session.calls] == ["POST", "GET", "POST", "GET"]
    assert session.calls[1][2]["timeout"] == 15
    assert session.calls[3][2]["timeout"] == 15


def test_headless_factory_source_does_not_import_template_generator_or_ollama_manager():
    source = Path("generation_two/tools/run_controlled_simulation_queue.py").read_text(encoding="utf-8")
    assert "TemplateGenerator" not in source
    assert "core.template_generator" not in source
    assert "ollama_manager" not in source
    assert "Ollama" not in source


def test_validate_expression_blocks_required_terms():
    blocked = [
        "fnd44_cashflow_accruals",
        "quantile",
        "trade_when",
        "self_corr",
        "ts_backfill",
        "bucket",
        "group_rank",
        "vec_avg",
        "reduce_sum",
        "power",
        "signed_power",
        "DATA_FIELD1",
    ]

    for token in blocked:
        assert validate_expression(f"{token}(close, 20)")


def test_no_db_or_step_wrapper_imports_or_calls():
    source = Path("generation_two/tools/run_controlled_simulation_queue.py").read_text(encoding="utf-8")
    forbidden = [
        "sqlite3",
        "backtest_storage",
        "generation_two_backtests.db",
        "step5",
        "step6",
        "gui",
        "mining_engine",
        "enhanced_template_generator_v3",
        "/submit",
    ]
    for token in forbidden:
        assert token not in source


def test_no_submit_alpha_endpoint_strings_introduced():
    paths = [
        Path("generation_two/tools/run_controlled_simulation_queue.py"),
        Path("generation_two/core/simulator_tester.py"),
        Path("generation_two/scripts/run_batch_chunk_headless.py"),
    ]
    forbidden = ["/submit_alpha", "/submit-alpha", "submitAlpha", "submit_alpha("]
    for path in paths:
        source = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in source


def test_cli_writes_outputs_dry_run(tmp_path):
    queue, policy = _fixture(tmp_path)
    out = tmp_path / "controlled_simulation_results.jsonl"
    summary_out = tmp_path / "controlled_simulation_run_summary.md"
    command = [
        sys.executable,
        "generation_two/tools/run_controlled_simulation_queue.py",
        "--queue",
        str(queue),
        "--policy",
        str(policy),
        "--out",
        str(out),
        "--summary-out",
        str(summary_out),
        "--max-items",
        "1",
        "--seed",
        "42",
    ]

    completed = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Mode: dry_run" in completed.stdout
    assert out.exists()
    assert summary_out.exists()
    decoded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert decoded[0]["simulation_status"] == "dry_run_planned"
