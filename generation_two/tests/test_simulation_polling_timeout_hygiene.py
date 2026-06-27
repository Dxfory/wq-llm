import pytest

from generation_two.core import simulator_tester as simulator_module
from generation_two.core.runtime_generation_stats import get_runtime_generation_stats
from generation_two.core.simulator_tester import SimulationSettings, SimulatorTester
from generation_two.core.template_validator import TemplateValidator


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = str(self._payload)
        self.headers = {}

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, progress_payloads, alpha_payload=None):
        self.progress_payloads = list(progress_payloads)
        self.alpha_payload = alpha_payload or {
            "is": {"sharpe": 0.2, "fitness": 0.1, "turnover": 0.3},
            "correlations": {},
        }
        self.alpha_get_count = 0

    def get(self, url, **kwargs):
        if "/alphas/" in url:
            self.alpha_get_count += 1
            return FakeResponse(200, self.alpha_payload)
        if self.progress_payloads:
            return FakeResponse(200, self.progress_payloads.pop(0))
        return FakeResponse(200, {"progress": 0.35})


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds if seconds > 0 else 1.0


class RecordingValidator:
    def __init__(self):
        self.learned = []

    def learn_from_simulation_error(self, template, error_message):
        self.learned.append((template, error_message))


class FakeTemplateGenerator:
    def __init__(self, validator):
        self.template_validator = validator


class ReauthTemplateGenerator(FakeTemplateGenerator):
    def __init__(self, validator):
        super().__init__(validator)
        self.auth_count = 0
        self.responses = []

    def setup_auth(self):
        self.auth_count += 1

    def make_api_request(self, method, url, **kwargs):
        if self.responses:
            return self.responses.pop(0)
        return FakeResponse(200, {"progress": 0.2})


@pytest.fixture(autouse=True)
def reset_runtime_stats():
    get_runtime_generation_stats().reset()


def make_tester(session, validator=None):
    tester = SimulatorTester(
        session=session,
        region_configs={},
        template_generator=FakeTemplateGenerator(validator) if validator else None,
    )
    tester.poll_interval = 0
    return tester


def test_progress_only_response_is_pending_then_running(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(simulator_module.time, "time", clock.time)
    monkeypatch.setattr(simulator_module.time, "sleep", clock.sleep)

    session = FakeSession([
        {"progress": 0.1},
        {"progress": 0.35},
        {"status": "COMPLETE", "alpha": "alpha_1"},
    ])
    tester = make_tester(session)
    tester.poll_interval = 31
    statuses = []

    result = tester.monitor_simulation(
        "https://example.test/sim/1",
        "ts_rank(close, 20)",
        "USA",
        SimulationSettings(),
        max_wait_time=120,
        progress_callback=lambda _percent, _message, status: statuses.append(status),
    )

    assert result.success is True
    assert result.alpha_id == "alpha_1"
    assert "PENDING" in statuses
    assert "RUNNING" in statuses
    assert get_runtime_generation_stats().snapshot()["simulation_progress_only_response"] == 2


def test_repeated_progress_only_response_does_not_call_refeed(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(simulator_module.time, "time", clock.time)
    monkeypatch.setattr(simulator_module.time, "sleep", clock.sleep)

    validator = RecordingValidator()
    session = FakeSession([{"progress": 0.15}, {"progress": 0.15}, {"progress": 0.15}])
    tester = make_tester(session, validator)

    result = tester.monitor_simulation(
        "https://example.test/sim/2",
        "ts_rank(close, 20)",
        "USA",
        SimulationSettings(),
        max_wait_time=3,
    )

    assert result.error_classification == "simulation_runtime_timeout"
    assert validator.learned == []
    stats = get_runtime_generation_stats().snapshot()
    assert stats["simulation_runtime_timeout"] == 1
    assert stats["simulation_timeout_no_refeed"] == 1


def test_stale_progress_timeout_releases_without_refeed(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(simulator_module.time, "time", clock.time)
    monkeypatch.setattr(simulator_module.time, "sleep", clock.sleep)

    validator = RecordingValidator()
    session = FakeSession([{"progress": 0.35}, {"progress": 0.35}])
    tester = make_tester(session, validator)
    tester.poll_interval = 301
    tester.sim_stale_progress_seconds = 300

    result = tester.monitor_simulation(
        "https://example.test/sim/3",
        "ts_rank(close, 20)",
        "USA",
        SimulationSettings(),
        max_wait_time=1000,
    )

    assert result.error_classification == "simulation_runtime_timeout"
    assert "simulation_runtime_timeout" in result.error_message
    assert result.simulation_url == "https://example.test/sim/3"
    assert validator.learned == []
    assert get_runtime_generation_stats().snapshot()["simulation_stale_timeout"] == 0


def test_simulation_timeout_does_not_call_template_validator(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(simulator_module.time, "time", clock.time)
    monkeypatch.setattr(simulator_module.time, "sleep", clock.sleep)

    validator = RecordingValidator()
    session = FakeSession([{"progress": 0.1}, {"progress": 0.2}])
    tester = make_tester(session, validator)

    result = tester.monitor_simulation(
        "https://example.test/sim/4",
        "ts_rank(close, 20)",
        "USA",
        SimulationSettings(),
        max_wait_time=2,
    )

    assert "simulation_runtime_timeout" in result.error_message
    assert result.error_classification == "simulation_runtime_timeout"
    assert result.simulation_url == "https://example.test/sim/4"
    assert validator.learned == []


def test_progress_only_stale_does_not_hard_fail_before_max_runtime(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(simulator_module.time, "time", clock.time)
    monkeypatch.setattr(simulator_module.time, "sleep", clock.sleep)

    session = FakeSession([{"progress": 0.2}, {"progress": 0.2}, {"status": "COMPLETE", "alpha": "alpha_ok"}])
    tester = make_tester(session)
    tester.poll_interval = 400
    tester.sim_stale_progress_seconds = 300

    result = tester.monitor_simulation(
        "https://example.test/sim/stale-warning",
        "ts_rank(close, 20)",
        "USA",
        SimulationSettings(),
        max_wait_time=1200,
    )

    assert result.success is True
    assert result.alpha_id == "alpha_ok"
    assert result.simulation_url == "https://example.test/sim/stale-warning"
    assert get_runtime_generation_stats().snapshot()["simulation_stale_timeout"] == 0


def test_401_reauth_with_template_generator_retries(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(simulator_module.time, "time", clock.time)
    monkeypatch.setattr(simulator_module.time, "sleep", clock.sleep)

    validator = RecordingValidator()
    generator = ReauthTemplateGenerator(validator)
    generator.responses = [
        FakeResponse(401, {"message": "expired"}),
        FakeResponse(200, {"status": "COMPLETE", "alpha": "alpha_after_auth"}),
        FakeResponse(200, {"is": {"sharpe": 1.0, "fitness": 0.8, "turnover": 0.3}, "correlations": {}}),
    ]
    tester = SimulatorTester(session=FakeSession([]), region_configs={}, template_generator=generator)
    tester.poll_interval = 0

    result = tester.monitor_simulation(
        "https://example.test/sim/auth",
        "ts_rank(close, 20)",
        "USA",
        SimulationSettings(),
        max_wait_time=30,
    )

    assert generator.auth_count == 1
    assert result.success is True
    assert result.alpha_id == "alpha_after_auth"
    assert result.simulation_url == "https://example.test/sim/auth"


def test_no_alpha_id_response_is_missing_alpha_not_syntax_error(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(simulator_module.time, "time", clock.time)
    monkeypatch.setattr(simulator_module.time, "sleep", clock.sleep)

    validator = RecordingValidator()
    session = FakeSession([{"status": "COMPLETE"}])
    tester = make_tester(session, validator)

    result = tester.monitor_simulation(
        "https://example.test/sim/5",
        "ts_rank(close, 20)",
        "USA",
        SimulationSettings(),
        max_wait_time=30,
    )

    assert result.error_classification == "simulation_missing_alpha_id"
    assert result.error_message == "simulation_missing_alpha_id"
    assert session.alpha_get_count == 0
    assert validator.learned == []
    assert get_runtime_generation_stats().snapshot()["simulation_missing_alpha_id"] == 1


def test_real_fastexpr_compile_error_may_call_refeed(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(simulator_module.time, "time", clock.time)
    monkeypatch.setattr(simulator_module.time, "sleep", clock.sleep)

    validator = RecordingValidator()
    session = FakeSession([
        {"status": "FAILED", "message": "FASTEXPR syntax error: unexpected character ','"},
    ])
    tester = make_tester(session, validator)

    result = tester.monitor_simulation(
        "https://example.test/sim/6",
        "bad_expr(",
        "USA",
        SimulationSettings(),
        max_wait_time=30,
    )

    assert result.error_classification == "simulation_compile_error"
    assert validator.learned[0][0] == "bad_expr("
    assert validator.learned[0][1].startswith("FASTEXPR syntax error: unexpected character ','")
    assert get_runtime_generation_stats().snapshot()["simulation_compile_error_refeed"] == 1


def test_template_validator_skips_lifecycle_refeed_by_default():
    validator = TemplateValidator(use_ast=False)

    fixed, fixes = validator.refeed_with_correction(
        "ts_rank(close, 20)",
        "simulation_runtime_timeout",
        region="USA",
    )

    assert fixed is None
    assert fixes == []
