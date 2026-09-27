import json
import threading
import time

from generation_two.brain_miner.service import (
    Check,
    LaneSpec,
    MiningService,
    ServiceConfig,
    render_checks,
)


class FakeClient:
    def __init__(self, permissions=("MULTI_SIMULATION",)):
        self.permissions = list(permissions)

    def list_alphas(self, params):
        assert params["status"] == "ACTIVE"
        return {"results": [{"regular": {"code": "rank(close)"}}, {"regular": {"code": "ts_rank(volume, 20)"}}, {"type": "SUPER"}]}


class FakeRunner:
    instances = []

    def __init__(self, client, store, pipeline, config, **kwargs):
        self.config = config
        self.kwargs = kwargs
        self.stopped = threading.Event()
        self.crash = kwargs["name"].endswith("TOP1000") and len([r for r in FakeRunner.instances if r.kwargs["name"] == kwargs["name"]]) == 0
        FakeRunner.instances.append(self)

    def run(self, **kwargs):
        if self.crash:
            raise RuntimeError("boom")
        self.stopped.wait(5)

    def stop(self):
        self.stopped.set()

    def shutdown(self, wait=False):
        self.stopped.set()


def test_service_config_load_and_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("WQ_MINER_CONFIG", raising=False)
    monkeypatch.delenv("WQ_MINER_DATA_DIR", raising=False)
    path = tmp_path / "miner.json"
    path.write_text(
        json.dumps(
            {
                "data_dir": str(tmp_path / "data"),
                "llm": {"enabled": False, "backend": "grok_cli"},
                "agents": {"evolve_every": 50, "memo_every": 90},
                "lanes": [{"region": "EUR", "universe": "TOP2500", "daily_budget": 900, "concurrency": 2, "bogus": 1}],
                "restart_delay": 5,
            }
        )
    )
    config = ServiceConfig.load(path)
    assert [l.name for l in config.lanes] == ["EUR_1_TOP2500"]
    assert config.lanes[0].daily_budget == 900 and not config.llm_enabled
    assert config.llm_backend == "grok_cli" and config.evolve_every == 50 and config.memo_every == 90
    assert config.restart_delay == 5.0
    assert [l.name for l in ServiceConfig().lanes] == ["USA_1_TOP3000", "USA_1_TOP1000"]


def test_lane_config_splits_data_dirs_and_respects_permissions(tmp_path):
    config = ServiceConfig(data_dir=tmp_path)
    spec = LaneSpec(universe="TOP1000", daily_budget=600, concurrency=3, settings={"decay": 4})
    cfg = MiningService(config, FakeClient()).lane_config(spec)
    assert cfg.db_path == tmp_path / "USA_1_TOP1000" / "miner.db"
    assert cfg.max_concurrent == 3 and cfg.daily_sim_budget == 600 and cfg.batch_size == 10
    assert cfg.base_settings.universe == "TOP1000" and cfg.base_settings.decay == 4
    single = MiningService(config, FakeClient(permissions=["CONSULTANT"])).lane_config(spec)
    assert single.batch_size == 1


def test_service_runs_lanes_restarts_crashes_and_stops(tmp_path):
    FakeRunner.instances = []
    config = ServiceConfig(data_dir=tmp_path, restart_delay=0.05, submitted_refresh_hours=0)
    service = MiningService(config, FakeClient(), runner_factory=FakeRunner)
    worker = threading.Thread(target=service.run_forever, kwargs={"poll_seconds": 0.02}, daemon=True)
    worker.start()
    try:
        deadline = time.time() + 5
        while len(FakeRunner.instances) < 3 and time.time() < deadline:
            time.sleep(0.02)
        names = [r.kwargs["name"] for r in FakeRunner.instances]
        assert names.count("USA_1_TOP1000") >= 2, "crashed lane must be rebuilt"
        assert "USA_1_TOP3000" in names
        while not (len(service.stores) == 2 and all(s.kv_get("submitted_alphas") for s in service.stores.values())) and time.time() < deadline:
            time.sleep(0.02)
        assert service.stores["USA_1_TOP3000"].kv_get("submitted_alphas") == ["rank(close)", "ts_rank(volume, 20)"]
    finally:
        service.stop()
        worker.join(5)
        service.wait(5)
    assert not worker.is_alive()
    assert all(not t.is_alive() for t in service._threads)


def test_render_checks_marks_failures():
    text = render_checks([Check("a", True, "fine"), Check("b", False, "bad", "do x"), Check("c", False, "meh", critical=False)])
    assert "[OK  ] a: fine" in text and "[FAIL] b: bad" in text and "-> do x" in text and "[WARN] c" in text
