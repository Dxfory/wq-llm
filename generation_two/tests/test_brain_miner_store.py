import hashlib
import json
import sqlite3
import threading

import pytest

from generation_two.brain_miner.store import NON_BLOCKING_CHECKS, ExperimentStore


def _settings(**overrides):
    payload = {"region": "USA", "universe": "TOP3000", "delay": 1}
    payload.update(overrides)
    return payload


def _stats(**overrides):
    payload = {
        "sharpe": 1.5,
        "fitness": 1.0,
        "turnover": 0.125,
        "returns": 0.25,
        "drawdown": 0.05,
        "margin": 0.015625,
        "longCount": 400,
        "shortCount": 380,
    }
    payload.update(overrides)
    return payload


@pytest.fixture
def store(tmp_path):
    db = ExperimentStore(tmp_path / "experiments.db")
    try:
        yield db
    finally:
        db.close()


def test_settings_hash_schema_and_parent_dirs(tmp_path):
    assert NON_BLOCKING_CHECKS == frozenset({"CLUSTER_TEST"})
    settings = {"b": 1, "a": [2, 3]}
    digest = ExperimentStore.settings_hash(settings)
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    assert digest == hashlib.sha1(payload.encode("utf-8")).hexdigest()
    assert ExperimentStore.settings_hash({"a": [2, 3], "b": 1}) == digest

    path = tmp_path / "nested" / "run.db"
    db = ExperimentStore(path)
    try:
        assert path.is_file()
        names = {row["name"] for row in db.query("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"experiments", "arm_stats", "kv", "schema_info"} <= names
        indexes = {row["name"] for row in db.query("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert {
            "idx_experiments_status",
            "idx_experiments_alpha_id",
            "idx_experiments_dataset_id",
            "idx_experiments_family",
            "idx_experiments_stage",
            "idx_experiments_parent_id",
        } <= indexes
        assert db.query("SELECT version FROM schema_info")[0]["version"] == 1
    finally:
        db.close()

    with sqlite3.connect(path) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"


def test_add_candidate_dedupe_and_batch_transaction(store):
    settings = _settings()
    first = store.add_candidate(
        "rank(close)",
        settings,
        expr_hash="h1",
        fields=["close"],
        meta={"note": "seed"},
        priority=1.5,
    )
    assert first is not None
    assert store.add_candidate("rank(close)", settings, expr_hash="h1", priority=9.0) is None
    assert store.exists("h1", settings) is True
    assert store.exists("missing", settings) is False
    assert store.get(999) is None
    row = store.get(first)
    assert row["priority"] == 1.5
    assert row["origin"] == "template"
    assert row["status"] == "pending"
    assert row["attempts"] == 0
    assert row["stage"] == 1
    assert row["region"] == "USA"
    assert row["universe"] == "TOP3000"
    assert row["delay"] == 1
    assert row["fields"] == ["close"]
    assert row["meta"] == {"note": "seed"}
    assert row["settings"]["region"] == "USA"
    assert row["checks"] == []
    assert row["submit_checks"] == []
    assert "settings_json" not in row
    assert "fields_json" not in row
    assert "meta_json" not in row
    assert "checks_json" not in row
    assert "submit_checks_json" not in row
    assert "T" in row["created_at"]

    other = _settings(decay=4)
    second = store.add_candidate("rank(close)", other, expr_hash="h1")
    assert second is not None
    assert store.exists("h1", other) is True

    with pytest.raises(KeyError):
        store.add_candidates(
            [
                {"expr": "rolled-back", "settings": settings, "expr_hash": "rollback"},
                {"settings": settings, "expr_hash": "missing-expr"},
            ]
        )
    assert store.exists("rollback", settings) is False

    inserted = store.add_candidates(
        [
            {"expr": "rank(close)", "settings": settings, "expr_hash": "h1", "priority": 8},
            {
                "expr": "ts_rank(volume, 20)",
                "settings": settings,
                "expr_hash": "h2",
                "origin": "mutation",
                "priority": 4,
                "stage": 3,
                "family": "growth",
                "dataset_id": "pv",
                "fields": ["close", "volume"],
                "meta": {"k": "v"},
                "parent_id": 42,
            },
            {"expr": "ts_rank(volume, 20)", "settings": settings, "expr_hash": "h2"},
        ]
    )
    assert inserted == 1
    pending = store.fetch_pending(10)
    child = next(item for item in pending if item["expr_hash"] == "h2")
    assert child["origin"] == "mutation"
    assert child["stage"] == 3
    assert child["family"] == "growth"
    assert child["dataset_id"] == "pv"
    assert child["fields"] == ["close", "volume"]
    assert child["meta"] == {"k": "v"}
    assert child["parent_id"] == 42
    assert child["priority"] == 4


def test_fetch_pending_order_and_filters(store):
    usa = _settings()
    chn = _settings(region="CHN", universe="TOP2000", delay=0)
    id_low = store.add_candidate("a", usa, expr_hash="a", priority=1)
    id_hi_early = store.add_candidate("b", usa, expr_hash="b", priority=5)
    id_hi_late = store.add_candidate("c", usa, expr_hash="c", priority=5)
    id_chn = store.add_candidate("d", chn, expr_hash="d", priority=10)
    id_zero = store.add_candidate("e", usa, expr_hash="e", priority=0)
    ordered = [row["id"] for row in store.fetch_pending(10)]
    assert ordered == [id_chn, id_hi_early, id_hi_late, id_low, id_zero]
    assert [row["id"] for row in store.fetch_pending(2)] == [id_chn, id_hi_early]
    assert [row["id"] for row in store.fetch_pending(10, region="USA")] == [
        id_hi_early,
        id_hi_late,
        id_low,
        id_zero,
    ]
    assert [row["id"] for row in store.fetch_pending(10, region="USA", universe="TOP3000", delay=1)] == [
        id_hi_early,
        id_hi_late,
        id_low,
        id_zero,
    ]
    assert [row["id"] for row in store.fetch_pending(10, delay=0)] == [id_chn]
    store.mark_running([id_hi_early])
    assert id_hi_early not in [row["id"] for row in store.fetch_pending(10)]


def test_running_requeue_and_sim_url(store):
    settings = _settings()
    id1 = store.add_candidate("a", settings, expr_hash="a", priority=2)
    id2 = store.add_candidate("b", settings, expr_hash="b", priority=1)
    id3 = store.add_candidate("c", settings, expr_hash="c", priority=3)
    store.mark_running([])
    store.set_sim_url([], "unused")
    store.mark_running([id1, id2], sim_url="sim://a")
    running_ids = [row["id"] for row in store.running()]
    assert running_ids == [id1, id2]
    assert store.get(id1)["status"] == "running"
    assert store.get(id1)["attempts"] == 1
    assert store.get(id1)["sim_url"] == "sim://a"
    assert store.get(id1)["started_at"]
    store.set_sim_url([id1], "sim://b")
    assert store.get(id1)["sim_url"] == "sim://b"
    assert store.get(id2)["sim_url"] == "sim://a"
    assert store.requeue_stale_running(100_000) == 0
    assert len(store.running()) == 2
    assert store.requeue_stale_running(-1) == 2
    assert store.running() == []
    requeued = store.get(id1)
    assert requeued["status"] == "pending"
    assert requeued["sim_url"] is None
    assert requeued["attempts"] == 1
    assert requeued["started_at"]
    pending_ids = [row["id"] for row in store.fetch_pending(10)]
    assert pending_ids == [id3, id1, id2]
    assert store.get(id3)["attempts"] == 0
    store.mark_running([id1])
    assert store.get(id1)["attempts"] == 2
    assert store.get(id1)["status"] == "running"


def test_record_result_pass_fail_and_cluster_test(store):
    settings = _settings()
    pass_id = store.add_candidate("pass-expr", settings, expr_hash="pass", family="value")
    fail_id = store.add_candidate("fail-expr", settings, expr_hash="fail")
    empty_id = store.add_candidate("empty-expr", settings, expr_hash="empty")
    cluster_id = store.add_candidate("cluster-expr", settings, expr_hash="cluster")
    store.mark_running([pass_id], sim_url="sim://pass")

    pass_checks = [
        {"name": "LOW_SHARPE", "result": "PASS", "limit": 1.25, "value": 2.0},
        {"name": "LOW_FITNESS", "result": "PASS", "value": 1.0},
        {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 0.75},
        {"name": "LOW_2Y_SHARPE", "result": "PASS", "value": 1.5},
        {"name": "CONCENTRATED_WEIGHT", "result": "WARNING", "value": 0.25},
        {"name": "MATCHES_COMPETITION", "result": "PENDING"},
        {"name": "CLUSTER_TEST", "result": "ERROR", "value": 0.0},
    ]
    passed = store.record_result(
        pass_id,
        alpha_id="A-PASS",
        is_stats=_stats(sharpe=2.0, fitness=1.0),
        checks=pass_checks,
        train={"sharpe": 1.25},
        test={"sharpe": 0.5},
    )
    assert passed["status"] == "done"
    assert passed["error"] is None
    assert passed["finished_at"]
    assert passed["attempts"] == 1
    assert passed["is_pass"] == 1
    assert passed["fail_names"] == ""
    assert "CLUSTER_TEST" not in passed["fail_names"]
    assert passed["sub_sharpe"] == 0.75
    assert passed["two_year_sharpe"] == 1.5
    assert passed["train_sharpe"] == 1.25
    assert passed["test_sharpe"] == 0.5
    assert passed["sharpe"] == 2.0
    assert passed["fitness"] == 1.0
    assert passed["turnover"] == 0.125
    assert passed["returns"] == 0.25
    assert passed["drawdown"] == 0.05
    assert passed["margin"] == 0.015625
    assert passed["long_count"] == 400
    assert passed["short_count"] == 380
    assert passed["alpha_id"] == "A-PASS"
    assert passed["checks"] == pass_checks
    assert passed["settings"]["delay"] == 1
    assert "checks_json" not in passed
    assert store.find_by_alpha("A-PASS")["id"] == pass_id
    assert store.find_by_alpha("missing") is None

    fail_checks = [
        {"name": "LOW_TURNOVER", "result": "ERROR", "value": 0.5},
        {"name": "LOW_SHARPE", "result": "FAIL", "value": 0.5},
        {"name": "CLUSTER_TEST", "result": "ERROR"},
        {"name": "LOW_2Y_SHARPE", "result": "FAIL", "value": 0.25},
        {"name": "SOME_PENDING", "result": "PENDING"},
        {"name": "CONCENTRATED_WEIGHT", "result": "WARNING"},
        {"name": "LOW_SHARPE", "result": "FAIL", "value": 0.5},
    ]
    failed = store.record_result(
        fail_id,
        alpha_id="A-FAIL",
        is_stats=_stats(sharpe=0.5, fitness=0.25),
        checks=fail_checks,
    )
    assert failed["is_pass"] == 0
    assert failed["fail_names"] == "LOW_2Y_SHARPE,LOW_SHARPE,LOW_TURNOVER"
    assert "CLUSTER_TEST" not in failed["fail_names"]
    assert "SOME_PENDING" not in failed["fail_names"]
    assert "CONCENTRATED_WEIGHT" not in failed["fail_names"]
    assert failed["two_year_sharpe"] == 0.25
    assert failed["sub_sharpe"] is None
    assert failed["train_sharpe"] is None
    assert failed["test_sharpe"] is None
    assert failed["status"] == "done"

    empty = store.record_result(empty_id, alpha_id="A-EMPTY", is_stats=_stats(), checks=[])
    assert empty["is_pass"] == 0
    assert empty["fail_names"] == ""

    only_cluster = store.record_result(
        cluster_id,
        alpha_id="A-CLUSTER",
        is_stats=_stats(),
        checks=[{"name": "CLUSTER_TEST", "result": "ERROR"}],
    )
    assert only_cluster["is_pass"] == 1
    assert only_cluster["fail_names"] == ""

    retry_id = store.add_candidate("retry-then-done", settings, expr_hash="retry-done")
    store.mark_running([retry_id])
    store.record_error(retry_id, "temporary", retryable=True, max_attempts=3)
    assert store.get(retry_id)["status"] == "pending"
    assert store.get(retry_id)["error"] == "temporary"
    store.mark_running([retry_id])
    done = store.record_result(
        retry_id,
        alpha_id="A-RETRY",
        is_stats=_stats(),
        checks=[{"name": "LOW_SHARPE", "result": "PASS", "value": 1.5}],
    )
    assert done["status"] == "done"
    assert done["error"] is None
    assert done["is_pass"] == 1


def test_record_error_retry_and_skip(store):
    settings = _settings()
    eid = store.add_candidate("err", settings, expr_hash="err", priority=5)
    store.record_error(eid, "e1", retryable=True, max_attempts=3)
    row = store.get(eid)
    assert row["status"] == "pending"
    assert row["error"] == "e1"
    assert row["finished_at"] is None
    assert row["attempts"] == 0
    assert eid in [item["id"] for item in store.fetch_pending(10)]

    store.mark_running([eid])
    store.record_error(eid, "e2", retryable=True, max_attempts=3)
    row = store.get(eid)
    assert row["status"] == "pending"
    assert row["error"] == "e2"
    assert row["finished_at"] is None
    assert row["attempts"] == 1

    store.mark_running([eid])
    store.record_error(eid, "e3", retryable=True, max_attempts=3)
    assert store.get(eid)["status"] == "pending"
    assert store.get(eid)["attempts"] == 2

    store.mark_running([eid])
    store.record_error(eid, "e4", retryable=True, max_attempts=3)
    row = store.get(eid)
    assert row["status"] == "error"
    assert row["error"] == "e4"
    assert row["finished_at"]
    assert row["attempts"] == 3
    assert eid not in [item["id"] for item in store.fetch_pending(10)]

    fatal_id = store.add_candidate("fatal", settings, expr_hash="fatal")
    store.mark_running([fatal_id])
    store.record_error(fatal_id, "fatal", retryable=False, max_attempts=3)
    fatal = store.get(fatal_id)
    assert fatal["status"] == "error"
    assert fatal["error"] == "fatal"
    assert fatal["finished_at"]
    assert fatal["attempts"] == 1

    skipped_id = store.add_candidate("skip", settings, expr_hash="skip")
    store.mark_skipped(skipped_id, "covered family")
    skipped = store.get(skipped_id)
    assert skipped["status"] == "skipped"
    assert skipped["error"] == "covered family"
    assert skipped["finished_at"]
    counts = store.counts_by_status()
    assert counts["error"] == 2
    assert counts["skipped"] == 1


def test_submit_check_submittable_rules(store):
    settings = _settings()

    def _done(expr_hash, sharpe, pass_is=True):
        exp_id = store.add_candidate(expr_hash, settings, expr_hash=expr_hash, priority=sharpe)
        checks = [{"name": "LOW_SHARPE", "result": "PASS" if pass_is else "FAIL", "value": sharpe}]
        store.record_result(
            exp_id,
            alpha_id=f"ID-{expr_hash}",
            is_stats=_stats(sharpe=sharpe),
            checks=checks,
        )
        return exp_id

    fail_id = _done("prod-fail", 0.5)
    pending_id = _done("prod-pending", 1.5)
    pass_id = _done("all-pass", 2.0)
    self_pending_id = _done("self-pending", 1.0)
    blocked_id = _done("is-fail", 3.0, pass_is=False)

    needs = [row["id"] for row in store.needs_submit_check(10)]
    assert needs == [pass_id, pending_id, self_pending_id, fail_id]
    assert blocked_id not in needs
    assert [row["id"] for row in store.needs_submit_check(2)] == [pass_id, pending_id]

    failed = store.record_submit_check(
        fail_id,
        [
            {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.25},
            {"name": "PROD_CORRELATION", "result": "FAIL", "value": 0.75},
        ],
    )
    assert failed["submittable"] == 0
    assert failed["self_corr"] == 0.25
    assert failed["prod_corr"] == 0.75
    assert failed["checked_at"]
    assert failed["submit_checks"][1]["result"] == "FAIL"
    assert "submit_checks_json" not in failed

    pending = store.record_submit_check(
        pending_id,
        [
            {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.25},
            {"name": "PROD_CORRELATION", "result": "PENDING"},
        ],
    )
    assert pending["submittable"] == 0
    assert pending["prod_corr"] is None
    assert pending["self_corr"] == 0.25

    self_pending = store.record_submit_check(
        self_pending_id,
        [
            {"name": "SELF_CORRELATION", "result": "PENDING", "value": 0.125},
            {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.25},
        ],
    )
    assert self_pending["submittable"] == 0
    assert self_pending["self_corr"] == 0.125

    passed = store.record_submit_check(
        pass_id,
        [
            {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.25},
            {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.5},
            {"name": "CLUSTER_TEST", "result": "ERROR"},
        ],
    )
    assert passed["submittable"] == 1
    assert passed["self_corr"] == 0.25
    assert passed["prod_corr"] == 0.5
    assert store.needs_submit_check(10) == []
    submittable = store.submittable_rows()
    assert [row["id"] for row in submittable] == [pass_id]
    assert submittable[0]["sharpe"] == 2.0


def test_arm_stats_kv_and_query_guard(store):
    store.arm_update("arm-a", 0.25)
    store.arm_update("arm-a", 1.2)
    store.arm_update("arm-a", -0.4)
    store.arm_update("arm-b", 0.5)
    assert store.arm_stats()["arm-a"] == (3, 1.25)
    assert store.arm_stats()["arm-b"] == (1, 0.5)

    assert store.kv_get("missing", 7) == 7
    assert store.kv_get("missing") is None
    store.kv_set("state", {"a": 1, "b": [1, 2]})
    assert store.kv_get("state") == {"a": 1, "b": [1, 2]}
    store.kv_set("state", 5)
    assert store.kv_get("state") == 5
    store.kv_set("empty", None)
    assert store.kv_get("empty", "fallback") is None

    parent = store.add_candidate("parent", _settings(), expr_hash="parent")
    child_a = store.add_candidate("child-a", _settings(), expr_hash="child-a", parent_id=parent)
    child_b = store.add_candidate("child-b", _settings(), expr_hash="child-b", parent_id=parent)
    other = store.add_candidate("other", _settings(), expr_hash="other", parent_id=parent + 50)
    assert [row["id"] for row in store.children_of(parent)] == [child_a, child_b]
    assert store.children_of(parent + 50)[0]["id"] == other

    store.record_result(child_a, alpha_id="C-A", is_stats=_stats(sharpe=1.0), checks=[{"name": "LOW_SHARPE", "result": "PASS"}])
    store.record_result(other, alpha_id="C-O", is_stats=_stats(sharpe=0.5), checks=[{"name": "LOW_SHARPE", "result": "FAIL"}])
    assert [row["id"] for row in store.done_rows()] == [child_a, other]
    assert [row["id"] for row in store.done_rows(since_id=child_a)] == [other]
    assert [row["id"] for row in store.done_rows(limit=1)] == [child_a]

    selected = store.query("SELECT id, status FROM experiments WHERE id = ?", (parent,))
    assert selected == [{"id": parent, "status": "pending"}]
    wide = store.query("SELECT * FROM experiments WHERE id = ?", (parent,))
    assert wide[0]["settings"]["region"] == "USA"
    assert "settings_json" not in wide[0]
    with pytest.raises(ValueError):
        store.query("DELETE FROM experiments")
    with pytest.raises(ValueError):
        store.query("UPDATE experiments SET status = 'done'")
    with pytest.raises(ValueError):
        store.query("INSERT INTO kv(key, value) VALUES ('a', 'b')")


def test_thread_safety(store):
    settings = _settings()
    errors = []

    def insert_unique(thread_id):
        try:
            for i in range(25):
                store.add_candidate(
                    f"expr-{thread_id}-{i}",
                    settings,
                    expr_hash=f"hash-{thread_id}-{i}",
                    priority=float(i),
                )
                if i % 7 == 0:
                    store.fetch_pending(3, region="USA")
                    store.counts_by_status()
        except Exception as exc:
            errors.append(exc)

    def insert_duplicate():
        try:
            store.add_candidate("shared", settings, expr_hash="shared-hash", priority=1.0)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=insert_unique, args=(n,)) for n in range(8)]
    threads.extend(threading.Thread(target=insert_duplicate) for _ in range(8))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert store.counts_by_status()["pending"] == 8 * 25 + 1
    shared = store.query(
        "SELECT COUNT(*) AS n FROM experiments WHERE expr_hash = ?",
        ("shared-hash",),
    )
    assert shared[0]["n"] == 1


def test_context_manager_reopen(tmp_path):
    path = tmp_path / "ctx.db"
    settings = _settings()
    with ExperimentStore(path) as db:
        assert db.add_candidate("rank(close)", settings, expr_hash="ctx") is not None
        assert db.exists("ctx", settings) is True
    reopened = ExperimentStore(path)
    try:
        assert reopened.exists("ctx", settings) is True
        assert reopened.counts_by_status()["pending"] == 1
    finally:
        reopened.close()


def test_below_limit_metric_warnings_block_and_rescore_updates_rows(tmp_path):
    store = ExperimentStore(tmp_path / "rescore.db")
    exp_id = store.add_candidate("rank(close)", {"region": "USA"}, expr_hash="warn")
    checks = [
        {"name": "LOW_SHARPE", "result": "WARNING", "limit": 1.58, "value": 1.05},
        {"name": "CLUSTER_TEST", "result": "WARNING", "limit": 1.58, "value": 0.6},
        {"name": "MATCHES_THEMES", "result": "WARNING"},
    ]
    row = store.record_result(exp_id, alpha_id="A1", is_stats={"sharpe": 1.05}, checks=checks)
    assert row["is_pass"] == 0
    assert row["fail_names"] == "LOW_SHARPE"
    store._require().execute("UPDATE experiments SET is_pass = 1, fail_names = '' WHERE id = ?", (exp_id,))
    store._require().commit()
    assert store.rescore() == 1
    assert store.get(exp_id)["is_pass"] == 0
    assert store.rescore() == 0
    store.close()
