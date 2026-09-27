import itertools

import pytest

from generation_two.brain_miner.brain_api import SimulationOutcome
from generation_two.brain_miner.config import MinerConfig
from generation_two.brain_miner.pipeline import URGENT, Pipeline, effective
from generation_two.brain_miner.runner import MiningRunner, is_retryable
from generation_two.brain_miner.store import ExperimentStore
from generation_two.brain_miner.templates import expansion_candidates, group_candidates, probe_candidates, refine_candidates


class FakeCatalog:
    def __init__(self, fields):
        self._fields = fields

    def field_types(self, dataset_ids=None):
        return {f["id"]: f["type"] for f in self._fields}

    def usable_fields(self, dataset_id, *, min_coverage=0.3, limit=None):
        rows = [f for f in self._fields if f["dataset"] == dataset_id]
        return rows[:limit] if limit else rows

    def ranked_datasets(self, **kwargs):
        return []


FIELDS = [
    {"id": "fld_alpha", "type": "MATRIX", "dataset": "ds1", "coverage": 0.9},
    {"id": "fld_beta", "type": "VECTOR", "dataset": "ds1", "coverage": 0.8},
]


@pytest.fixture
def setup(tmp_path):
    config = MinerConfig(data_dir=tmp_path)
    store = ExperimentStore(config.db_path)
    pipeline = Pipeline(store, config, catalog=FakeCatalog(FIELDS))
    yield config, store, pipeline
    store.close()


def _done(store, pipeline, exp_id, *, sharpe, fitness, turnover=0.1, checks=None):
    return store.record_result(
        exp_id,
        alpha_id=f"A{exp_id}",
        is_stats={"sharpe": sharpe, "fitness": fitness, "turnover": turnover, "returns": 0.05, "drawdown": 0.05, "margin": 0.001, "longCount": 1000, "shortCount": 1000},
        checks=checks if checks is not None else [{"name": "LOW_SHARPE", "result": "FAIL", "limit": 1.58, "value": sharpe}],
    )


def test_effective_sign_flip_depends_on_region():
    assert effective({"sharpe": -1.4, "fitness": -0.8, "region": "USA"}) == (-1, 1.4, 0.8)
    assert effective({"sharpe": -1.4, "fitness": -0.8, "region": "CHN"}) == (1, -1.4, -0.8)
    assert effective({"sharpe": None}) == (1, 0.0, 0.0)


def test_templates_are_valid_fastexpr(setup):
    _, _, pipeline = setup
    base = "winsorize(ts_backfill(fld_alpha, 120), std=4)"
    candidates = (
        probe_candidates("fld_alpha")
        + probe_candidates("fld_beta", "VECTOR")
        + expansion_candidates("fld_alpha", sign=-1)
        + group_candidates(f"ts_rank({base}, 66)")
        + refine_candidates(
            f"ts_rank({base}, 66)",
            ["HIGH_TURNOVER", "LOW_SUB_UNIVERSE_SHARPE", "LOW_SHARPE"],
            turnover=0.5,
            settings={"decay": 6, "neutralization": "SUBINDUSTRY"},
        )
    )
    for cand in candidates:
        result = pipeline.validator.validate(cand.expr)
        assert result.ok, (cand.expr, result.errors)


def test_seed_dataset_enqueues_probes_and_dedupes(setup):
    _, store, pipeline = setup
    first = pipeline.seed_dataset("ds1")
    assert first == 9
    assert pipeline.seed_dataset("ds1") == 0
    assert store.kv_get("seeded_datasets") == ["ds1"]
    rows = store.fetch_pending(50)
    assert all(r["stage"] == 1 and r["origin"] == "probe" for r in rows)
    assert all(r["settings"]["region"] == "USA" and r["settings"]["decay"] == 6 for r in rows)


def test_negative_usa_probe_spawns_flip_expansion_and_groups(setup):
    _, store, pipeline = setup
    pipeline.seed_dataset("ds1")
    probe = next(r for r in store.fetch_pending(50) if r["family"] == "probe:ts_rank_66" and "fld_alpha" in r["expr"])
    row = _done(store, pipeline, probe["id"], sharpe=-1.3, fitness=-0.9)
    added = pipeline.on_result(row)
    children = store.children_of(probe["id"])
    assert added == len(children) > 0
    flips = [c for c in children if c["origin"] == "flip"]
    assert len(flips) == 1 and flips[0]["priority"] >= URGENT
    assert flips[0]["expr"].startswith("-")
    assert any(c["origin"] == "expand" for c in children)
    assert any(c["origin"] == "group" and "-ts_rank" in c["expr"] for c in children)
    assert pipeline.on_result(row) == 0


def test_negative_chn_probe_is_not_flipped(setup):
    _, store, pipeline = setup
    pid = store.add_candidate(
        "ts_rank(winsorize(ts_backfill(fld_alpha, 120), std=4), 66)",
        pipeline.base_settings({"region": "CHN", "universe": "TOP2000U"}),
        expr_hash="h-chn",
        family="probe:ts_rank_66",
        dataset_id="ds1",
        fields=["fld_alpha"],
        origin="probe",
    )
    row = _done(store, pipeline, pid, sharpe=-2.0, fitness=-1.0)
    assert pipeline.on_result(row) == 0


def test_strong_group_result_spawns_targeted_refinements(setup):
    _, store, pipeline = setup
    pid = store.add_candidate(
        "group_rank(ts_rank(winsorize(ts_backfill(fld_alpha, 120), std=4), 66), sector)",
        pipeline.base_settings(),
        expr_hash="h-group",
        stage=2,
        family="group:group_rank:sector",
        dataset_id="ds1",
        fields=["fld_alpha"],
        origin="group",
    )
    checks = [
        {"name": "LOW_SHARPE", "result": "PASS", "limit": 1.58, "value": 1.7},
        {"name": "LOW_FITNESS", "result": "FAIL", "limit": 1.0, "value": 0.8},
        {"name": "HIGH_TURNOVER", "result": "PASS", "limit": 0.7, "value": 0.45},
    ]
    row = _done(store, pipeline, pid, sharpe=1.7, fitness=0.8, turnover=0.45, checks=checks)
    assert pipeline.reward(row) > 0
    added = pipeline.on_result(row)
    children = store.children_of(pid)
    assert added == len(children) > 0
    assert all(c["stage"] == 3 and c["priority"] >= URGENT for c in children)
    assert any("trade_when" in c["expr"] for c in children)
    assert any(c["settings"]["decay"] != 6 for c in children)


def test_is_retryable_classification():
    assert is_retryable("polling /simulations/x timed out after 3600s")
    assert is_retryable("BRAIN GET /x failed after 8 attempts (HTTP 503)")
    assert not is_retryable('Attempted to use unknown variable "foo"')


class FakeClient:
    def __init__(self, sharpe_for):
        self.sharpe_for = sharpe_for
        self.batches = {}
        self.counter = itertools.count(1)
        self.checked = []

    def start_simulations(self, payloads):
        url = f"https://api.worldquantbrain.com/simulations/p{next(self.counter)}"
        self.batches[url] = [p["regular"] for p in payloads]
        return url

    def wait_simulation(self, url, *, timeout=0):
        return [SimulationOutcome(status="COMPLETE", alpha_id=f"AL{abs(hash(e)) % 10**8}", expr=e) for e in self.batches[url]]

    def get_alpha(self, alpha_id):
        expr = next(e for batch in self.batches.values() for e in batch if f"AL{abs(hash(e)) % 10**8}" == alpha_id)
        sharpe = self.sharpe_for(expr)
        passing = sharpe >= 1.6
        checks = [
            {"name": "LOW_SHARPE", "result": "PASS" if passing else "FAIL", "limit": 1.58, "value": sharpe},
            {"name": "LOW_FITNESS", "result": "PASS" if passing else "FAIL", "limit": 1.0, "value": sharpe * 0.8},
        ]
        return {"is": {"sharpe": sharpe, "fitness": sharpe * 0.8, "turnover": 0.12, "returns": 0.08, "drawdown": 0.04, "margin": 0.001, "longCount": 1500, "shortCount": 1500, "checks": checks}, "train": {"sharpe": sharpe}, "test": {"sharpe": sharpe}}

    def check_alpha(self, alpha_id, *, timeout=0):
        self.checked.append(alpha_id)
        return [
            {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.3, "limit": 0.7},
            {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.5, "limit": 0.7},
        ]

    def set_alpha_properties(self, *args, **kwargs):
        pass


def test_runner_end_to_end_with_fake_client(setup):
    config, store, pipeline = setup
    config.max_concurrent = 2
    config.report_every_seconds = 0

    def sharpe_for(expr):
        if "fld_alpha" in expr and "group_" in expr:
            return 1.9
        if "fld_alpha" in expr:
            return 1.1
        return 0.2

    client = FakeClient(sharpe_for)
    pipeline.seed_dataset("ds1")
    runner = MiningRunner(client, store, pipeline, config, sleep=lambda s: None)
    stats = runner.run(max_simulations=200, auto_seed=False)
    runner.shutdown(wait=True)
    counts = store.counts_by_status()
    assert counts.get("error", 0) == 0
    assert stats.completed == counts.get("done", 0) > 9
    assert store.query("SELECT COUNT(*) AS n FROM experiments WHERE stage = 2")[0]["n"] > 0
    assert client.checked, "passing alphas must get a submission check"
    assert stats.submittable
    assert (config.data_dir / "report.md").exists()


def test_replay_is_idempotent_and_honours_new_thresholds(setup):
    config, store, pipeline = setup
    pid = store.add_candidate(
        "rank(winsorize(ts_backfill(fld_alpha, 120), std=4))",
        pipeline.base_settings(),
        expr_hash="h-replay",
        family="probe:rank",
        dataset_id="ds1",
        fields=["fld_alpha"],
        origin="expand",
    )
    _done(store, pipeline, pid, sharpe=0.75, fitness=0.35)
    assert pipeline.replay() == 0
    config.thresholds.group_stage_sharpe = 0.7
    first = pipeline.replay()
    assert first > 0
    assert pipeline.replay() == 0


def test_prod_correlation_probe_marks_field_crowded_and_skips_pending(setup):
    _, store, pipeline = setup
    pipeline.seed_dataset("ds1")
    gid = store.add_candidate(
        "group_rank(rank(winsorize(ts_backfill(fld_alpha, 120), std=4)), subindustry)",
        pipeline.base_settings(),
        expr_hash="h-corr",
        stage=2,
        family="group:group_rank:subindustry",
        dataset_id="ds1",
        fields=["fld_alpha"],
        origin="group",
    )
    row = _done(store, pipeline, gid, sharpe=1.4, fitness=0.6)
    assert pipeline.wants_corr_probe(row)
    pipeline.mark_corr_probe(row)
    assert not pipeline.wants_corr_probe(row)
    checked = store.record_submit_check(gid, [{"name": "PROD_CORRELATION", "result": "FAIL", "limit": 0.7, "value": 0.82}])
    pending_alpha = [r for r in store.fetch_pending(100) if "fld_alpha" in r["fields"]]
    assert pending_alpha
    skipped = pipeline.apply_correlation(checked)
    assert skipped == len(pending_alpha)
    assert not [r for r in store.fetch_pending(100) if "fld_alpha" in r["fields"]]
    assert [r for r in store.fetch_pending(100) if "fld_beta" in r["fields"]]
    assert pipeline.is_crowded(row)
    assert pipeline.on_result(row) == 0


def test_rank_parents_get_magnitude_preserving_group_variants():
    base = "winsorize(ts_backfill(fld_alpha, 120), std=4)"
    cands = group_candidates(f"-rank({base})")
    raw = [c for c in cands if "_raw:" in c.family]
    assert raw and all(c.expr.split("(", 1)[1].startswith(f"-{base}") for c in raw)
    assert not [c for c in group_candidates(f"ts_rank({base}, 66)") if "_raw:" in c.family]
    tails = refine_candidates(f"group_rank(-rank({base}), subindustry)", ["LOW_FITNESS"], turnover=0.13, settings={"decay": 6})
    assert any(c.family == "refine:tail_weight2" for c in tails)
    assert not any(c.family.startswith("refine:decay") for c in tails)


def test_runner_stop_returns_after_drain_window(setup):
    import threading
    import time

    config, store, pipeline = setup
    pipeline.seed_dataset("ds1")

    class SlowClient(FakeClient):
        def wait_simulation(self, url, *, timeout=0):
            time.sleep(1.5)
            return super().wait_simulation(url, timeout=timeout)

    runner = MiningRunner(SlowClient(lambda e: 0.1), store, pipeline, config, sleep=lambda s: time.sleep(0.01))
    result = {}
    worker = threading.Thread(target=lambda: result.setdefault("stats", runner.run(auto_seed=False, drain_seconds=0.2)))
    worker.start()
    deadline = time.time() + 5
    while runner.stats.launched == 0 and time.time() < deadline:
        time.sleep(0.01)
    started = time.time()
    runner.stop()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert time.time() - started < 1.2
    assert result["stats"].launched > 0
    runner.shutdown(wait=True)
    assert store.counts_by_status().get("running", 0) == 0


def test_refinement_depth_is_capped(setup):
    _, store, pipeline = setup
    checks = [{"name": "LOW_FITNESS", "result": "FAIL", "limit": 1.0, "value": 0.6}]
    ids = []
    for depth in (1, 2):
        ids.append(
            store.add_candidate(
                f"group_rank(rank(winsorize(ts_backfill(fld_alpha, 120), std=4)), sector) * {depth}",
                pipeline.base_settings(),
                expr_hash=f"h-depth-{depth}",
                stage=3,
                family="refine:decay10",
                dataset_id="ds1",
                fields=["fld_alpha"],
                origin="refine",
                meta={"refine_depth": depth},
            )
        )
    shallow = _done(store, pipeline, ids[0], sharpe=1.5, fitness=0.6, turnover=0.13, checks=checks)
    deep = _done(store, pipeline, ids[1], sharpe=1.5, fitness=0.6, turnover=0.13, checks=checks)
    assert pipeline.on_result(shallow) > 0
    assert all(c["meta"].get("refine_depth") == 2 for c in store.children_of(ids[0]))
    assert pipeline.on_result(deep) == 0


def test_field_followup_budget_stops_group_and_refine(setup):
    config, store, pipeline = setup
    config.max_followups_per_field = 3
    for i in range(3):
        store.add_candidate(
            f"group_rank(rank(winsorize(ts_backfill(fld_alpha, 120), std=4)), sector) * {i + 2}",
            pipeline.base_settings(),
            expr_hash=f"h-budget-{i}",
            stage=2,
            dataset_id="ds1",
            fields=["fld_alpha"],
            origin="group",
        )
    pid = store.add_candidate(
        "ts_rank(winsorize(ts_backfill(fld_alpha, 120), std=4), 66)",
        pipeline.base_settings(),
        expr_hash="h-budget-parent",
        family="expand:ts_rank",
        dataset_id="ds1",
        fields=["fld_alpha"],
        origin="expand",
    )
    row = _done(store, pipeline, pid, sharpe=1.4, fitness=0.7)
    assert pipeline.on_result(row) == 0
    config.max_followups_per_field = 100
    assert pipeline.on_result(row) > 0


class RankedCatalog(FakeCatalog):
    def ranked_datasets(self, **kwargs):
        exclude = set(kwargs.get("exclude") or ())

        class Score:
            def __init__(self, dataset_id):
                self.dataset_id = dataset_id

        return [Score(d) for d in ("ds1", "ds2") if d not in exclude]


def test_runner_auto_seeds_when_probe_queue_is_low_even_with_other_pending(setup):
    config, store, _ = setup
    fields = FIELDS + [{"id": "fld_gamma", "type": "MATRIX", "dataset": "ds2", "coverage": 0.9}]
    pipeline = Pipeline(store, config, catalog=RankedCatalog(fields))
    for i in range(30):
        store.add_candidate(
            f"group_rank(rank(winsorize(ts_backfill(fld_alpha, 120), std=4)), sector) * {i + 2}",
            pipeline.base_settings(),
            expr_hash=f"h-other-{i}",
            stage=2,
            family="group:group_rank:sector",
            dataset_id="ds0",
            fields=["fld_alpha"],
            origin="group",
            priority=50,
        )
    runner = MiningRunner(FakeClient(lambda e: 0.1), store, pipeline, config, sleep=lambda s: None)
    runner.run(max_simulations=10, auto_seed=True)
    runner.shutdown(wait=True)
    assert "ds1" in (store.kv_get("seeded_datasets") or [])


def test_pending_prod_correlation_allows_limited_reprobes(setup):
    _, store, pipeline = setup
    gid = store.add_candidate(
        "group_rank(rank(winsorize(ts_backfill(fld_alpha, 120), std=4)), industry)",
        pipeline.base_settings(),
        expr_hash="h-pending",
        stage=2,
        dataset_id="ds1",
        fields=["fld_alpha"],
        origin="group",
    )
    row = _done(store, pipeline, gid, sharpe=1.4, fitness=0.6)
    for attempt in range(3):
        assert pipeline.wants_corr_probe(row) == (attempt < 3)
        pipeline.mark_corr_probe(row)
        checked = store.record_submit_check(gid, [{"name": "PROD_CORRELATION", "result": "PENDING"}])
        assert pipeline.apply_correlation(checked) == 0
    assert not pipeline.wants_corr_probe(row)
    assert not pipeline.is_crowded(row)


def test_auto_seed_prefers_under_represented_categories(setup):
    config, store, _ = setup

    class CatCatalog(FakeCatalog):
        CATS = {"m1": "model", "m2": "model", "f1": "fundamental"}

        def dataset(self, dataset_id):
            return {"id": dataset_id, "category": {"id": self.CATS.get(dataset_id, "")}}

        def ranked_datasets(self, **kwargs):
            exclude = set(kwargs.get("exclude") or ())

            class Score:
                def __init__(self, dataset_id, category):
                    self.dataset_id, self.category = dataset_id, category

            return [Score(d, c) for d, c in (("m2", "model"), ("f1", "fundamental")) if d not in exclude]

    fields = [{"id": f"fld_{d}", "type": "MATRIX", "dataset": d, "coverage": 0.9} for d in ("m1", "m2", "f1")]
    pipeline = Pipeline(store, config, catalog=CatCatalog(fields))
    pipeline.seed_dataset("m1")
    assert pipeline.auto_seed() == "f1"
    assert pipeline.auto_seed() == "m2"


def test_high_self_correlation_also_marks_field_crowded(setup):
    _, store, pipeline = setup
    pipeline.seed_dataset("ds1")
    gid = store.add_candidate(
        "group_rank(rank(winsorize(ts_backfill(fld_alpha, 120), std=4)), sector)",
        pipeline.base_settings(),
        expr_hash="h-self",
        stage=2,
        dataset_id="ds1",
        fields=["fld_alpha"],
        origin="group",
    )
    _done(store, pipeline, gid, sharpe=1.6, fitness=1.3)
    checked = store.record_submit_check(
        gid,
        [
            {"name": "SELF_CORRELATION", "result": "FAIL", "limit": 0.7, "value": 0.76},
            {"name": "PROD_CORRELATION", "result": "PENDING"},
        ],
    )
    assert pipeline.apply_correlation(checked) > 0
    assert pipeline.is_crowded(checked)


def test_combos_blend_long_signals_and_ignore_field_crowding(setup):
    config, store, _ = setup
    fields = FIELDS + [{"id": "fld_gamma", "type": "MATRIX", "dataset": "ds2", "coverage": 0.9}]
    pipeline = Pipeline(store, config, catalog=FakeCatalog(fields))
    size = 'densify(bucket(group_rank(cap, sector), range="0,1,0.1"))'
    exprs = {
        "fld_alpha": f"group_rank(group_rank(ts_rank(winsorize(ts_backfill(fld_alpha, 120), std=4), 120), {size}), industry)",
        "fld_gamma": f"group_zscore(ts_zscore(winsorize(ts_backfill(fld_gamma, 120), std=4), 252), {size})",
    }
    for i, (fld, expr) in enumerate(exprs.items()):
        eid = store.add_candidate(expr, pipeline.base_settings(), expr_hash=f"h-combo-{i}", stage=3, family="refine:x",
                                  dataset_id="ds1" if fld == "fld_alpha" else "ds2", fields=[fld], origin="refine")
        _done(store, pipeline, eid, sharpe=2.1 - 0.3 * i, fitness=1.4)
    store.kv_set("crowded:USA:fld_alpha", True)
    added = pipeline.enqueue_combos()
    combos = [r for r in store.fetch_pending(50) if r["origin"] == "combo"]
    assert added == len(combos) == 2
    assert all(r["stage"] == 4 and r["priority"] >= URGENT for r in combos)
    assert all(pipeline.validator.validate(r["expr"]).operator_count > config.max_operators for r in combos)
    row = _done(store, pipeline, combos[0]["id"], sharpe=2.4, fitness=1.6)
    assert not pipeline.is_crowded(row)
    checked = store.record_submit_check(row["id"], [{"name": "PROD_CORRELATION", "result": "FAIL", "limit": 0.7, "value": 0.75}])
    assert pipeline.apply_correlation(checked) == 0
    assert not store.kv_get("crowded:USA:fld_gamma")


def test_runner_respects_daily_budget_and_platform_limit(setup):
    import time as _time

    config, store, pipeline = setup
    config.daily_sim_budget = 6
    pipeline.seed_dataset("ds1")
    offset = {"t": 0.0}
    clock = lambda: _time.time() + offset["t"]

    def fake_sleep(seconds):
        offset["t"] += seconds

    runner = MiningRunner(FakeClient(lambda e: 0.1), store, pipeline, config, clock=clock, sleep=fake_sleep)
    stats = runner.run(auto_seed=False, max_hours=0.01, idle_exit=False)
    runner.shutdown(wait=True)
    assert stats.launched == 6
    assert store.kv_get("paused_until") > _time.time()
    assert store.counts_by_status().get("pending") == 3

    config2 = MinerConfig(data_dir=config.data_dir / "second")
    store2 = ExperimentStore(config2.db_path)
    pipeline2 = Pipeline(store2, config2, catalog=FakeCatalog(FIELDS))
    runner2 = MiningRunner(FakeClient(lambda e: 0.1), store2, pipeline2, config2, sleep=lambda s: None)
    row = {"id": store2.add_candidate("rank(close)", pipeline2.base_settings(), expr_hash="h-limit")}
    runner2._record_outcome(
        {**store2.get(row["id"])},
        SimulationOutcome(status="ERROR", message="You are 120 simulations away from breaching the daily simulation limit."),
    )
    assert runner2._paused_until > _time.time()
    assert store2.get(row["id"])["status"] == "pending"
    runner2.shutdown(wait=True)
    store2.close()


class FakeTeam:
    enabled = True

    def __init__(self):
        self.rescued, self.researched, self.evolved, self.memos = [], [], 0, 0

    def wants_rescue(self, row):
        if row["id"] in [r["id"] for r in self.rescued]:
            return False
        near_miss = (row.get("sharpe") or 0) >= 1.0 and not row.get("is_pass")
        failed_check = bool(row.get("checked_at")) and not row.get("submittable")
        return near_miss or failed_check

    def rescue(self, row):
        self.rescued.append(row)
        return 0

    def research_dataset(self, dataset_id):
        self.researched.append(dataset_id)
        return 0

    def evolve(self):
        self.evolved += 1
        return 0

    def update_memo(self):
        self.memos += 1
        return "memo"


class FakeResearcher:
    enabled = True

    def annotations(self, dataset_id):
        return {}

    def normalized_probes(self, dataset_id):
        return []

    def wants_repair(self, row):
        return False


class YearlyClient(FakeClient):
    def yearly_stats(self, alpha_id):
        return [{"year": "2023", "sharpe": 0.4, "returns": 0.01, "turnover": 0.1, "fitness": 0.2, "stage": "TEST", "pnl": 1}]

    def self_correlations(self, alpha_id):
        return [{"id": "SUB1", "name": "old", "correlation": 0.81, "sharpe": 1.65, "fitness": 1.2, "turnover": 0.03}]

    def check_alpha(self, alpha_id, *, timeout=0):
        return [{"name": "SELF_CORRELATION", "result": "FAIL", "value": 0.81, "limit": 0.7}, {"name": "PROD_CORRELATION", "result": "PENDING"}]


def test_runner_drives_agent_team_rescue_research_and_evolution(setup):
    config, store, _ = setup
    fields = FIELDS + [{"id": "fld_gamma", "type": "MATRIX", "dataset": "ds2", "coverage": 0.9}]
    pipeline = Pipeline(store, config, catalog=RankedCatalog(fields))
    pipeline.seed_dataset("ds1")
    team = FakeTeam()

    def sharpe_for(expr):
        return 1.7 if "group_" in expr else (1.1 if "fld_alpha" in expr else 0.1)

    runner = MiningRunner(
        YearlyClient(sharpe_for), store, pipeline, config, sleep=lambda s: None,
        researcher=FakeResearcher(), team=team, llm_workers=2, evolve_every=5, memo_every=10,
    )
    runner.run(max_simulations=60, auto_seed=False)
    runner.shutdown(wait=True)
    assert team.rescued, "near misses must be sent to the rescue agent"
    assert all(r["meta"].get("yearly") for r in team.rescued)
    assert any(r["meta"].get("self_corr_peers") for r in team.rescued), "failed self-correlation rows carry peers"
    assert team.researched and team.researched[0] in ("ds1", "ds2")
    assert team.evolved >= 1 and team.memos >= 1
