import json
import logging
import threading

import pytest

from generation_two.brain_miner.config import MinerConfig
from generation_two.brain_miner.fastexpr import substitute, to_source
from generation_two.brain_miner.llm import LLMError
from generation_two.brain_miner.llm_research import LLMResearcher
from generation_two.brain_miner.pipeline import URGENT, Pipeline
from generation_two.brain_miner.store import ExperimentStore
from generation_two.brain_miner.templates import Candidate
from generation_two.brain_miner.typesys import signature_names

DATASET = "fundamental6"
CURRENCY = "ts_rank(winsorize(ts_backfill(X, 120), std=4), 66)"
VECTOR = "ts_rank(winsorize(ts_backfill(vec_avg(X), 120), std=4), 66)"
MULTI = "ts_rank(winsorize(ts_backfill(X, 120), std=4), 66) + ts_zscore(Y, 60)"
ONLY_Y = "ts_zscore(winsorize(ts_backfill(Y, 120), std=4), 22)"
BROKEN = "ts_rank(X)"


class FakeLLM:
    def __init__(self, replies=None, *, configured=True):
        self.replies = list(replies or [])
        self.calls = []
        self.configured = configured

    def is_configured(self):
        return self.configured

    def chat(self, messages, json_mode=True, **kwargs):
        self.calls.append({"messages": messages, "json_mode": json_mode})
        if not self.replies:
            raise AssertionError("unexpected LLM call")
        item = self.replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeCatalog:
    def __init__(self, dataset, fields):
        self._dataset = dataset
        self._fields = list(fields)

    def dataset(self, dataset_id):
        if self._dataset and self._dataset.get("id") == dataset_id:
            return dict(self._dataset)
        return None

    def usable_fields(self, dataset_id, min_coverage=0.3, limit=None):
        rows = [field for field in self._fields if field.get("dataset") == dataset_id]
        return rows[:limit] if limit else rows

    def field_types(self, dataset_ids=None):
        return {field["id"]: field["type"] for field in self._fields}

    def ranked_datasets(self, **kwargs):
        return []


def _field(fid, type_="MATRIX", dataset=DATASET, coverage=0.8):
    return {"id": fid, "type": type_, "dataset": dataset, "coverage": coverage, "description": fid}


def _ann(fid, **overrides):
    row = {
        "id": fid,
        "concept": fid,
        "unit": "ratio",
        "update_frequency": "quarterly",
        "signal_candidate": True,
        "normalizer": "none",
        "direction": "positive",
        "notes": "",
    }
    row.update(overrides)
    return row


def _open(tmp_path, llm, fields, dataset, **kwargs):
    settings = kwargs.pop("settings", None)
    config = MinerConfig(data_dir=tmp_path)
    if settings:
        config.base_settings = config.base_settings.with_overrides(**settings)
    store = ExperimentStore(config.db_path)
    catalog = FakeCatalog(dataset, fields)
    pipeline = Pipeline(store, config, catalog=catalog)
    researcher = LLMResearcher(llm, store, pipeline, catalog, cache_dir=tmp_path / "cache", **kwargs)
    return store, pipeline, researcher


def _payload(call):
    messages = call["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    return json.loads(messages[1]["content"])


def _done(store, settings, *, expr, expr_hash, sharpe, dataset_id=DATASET, checks=None, stage=2, fields=None, stats=None):
    exp_id = store.add_candidate(
        expr,
        settings,
        expr_hash=expr_hash,
        stage=stage,
        family="seed",
        dataset_id=dataset_id,
        fields=fields or ["sales"],
        origin="group",
    )
    assert exp_id is not None
    body = {
        "sharpe": sharpe,
        "fitness": 0.4,
        "turnover": 0.15,
        "returns": 0.02,
        "drawdown": 0.03,
        "margin": 0.002,
        "longCount": 100,
        "shortCount": 80,
    }
    if stats:
        body.update(stats)
    return store.record_result(
        exp_id,
        alpha_id=f"A{exp_id}",
        is_stats=body,
        checks=checks if checks is not None else [{"name": "LOW_SHARPE", "result": "PASS", "value": sharpe, "limit": 1.25}],
    )


def test_annotations_chunk_cache_and_drop_ids_outside_the_chunk(tmp_path):
    fields = [_field(name, dataset="ds") for name in ("a", "b", "c", "d", "e")]
    dataset = {"id": "ds", "name": "Deep", "description": "reported items", "category": "fundamental"}
    replies = [
        json.dumps({"fields": [_ann("a", concept="alpha"), _ann("b"), _ann("c", concept="wrong")]}),
        json.dumps({"fields": [_ann("d", unit="price")]}),
        json.dumps({"fields": [_ann("e", signal_candidate=False, unit="date")]}),
    ]
    llm = FakeLLM(replies)
    store, _pipeline, researcher = _open(tmp_path, llm, fields, dataset, annotation_chunk=2)
    try:
        first = researcher.annotations("ds")
        assert list(first) == ["a", "b", "d", "e"]
        assert "c" not in first
        assert first["a"]["concept"] == "alpha"
        assert first["a"]["signal_candidate"] is True
        assert first["d"]["unit"] == "price"
        assert first["e"]["signal_candidate"] is False
        assert len(llm.calls) == 3
        assert llm.calls[0]["json_mode"] is True
        chunks = [_payload(call)["fields"] for call in llm.calls]
        assert [[field["id"] for field in chunk] for chunk in chunks] == [["a", "b"], ["c", "d"], ["e"]]
        assert _payload(llm.calls[0])["dataset"]["name"] == "Deep"
        path = tmp_path / "cache" / "annotations" / "ds.json"
        assert json.loads(path.read_text(encoding="utf-8")) == first
        assert not list((tmp_path / "cache").rglob("*.tmp"))
        again = researcher.annotations("ds")
        assert again == first
        assert len(llm.calls) == 3
    finally:
        store.close()


def test_empty_annotation_is_not_cached(tmp_path):
    llm = FakeLLM(['{"fields": []}'])
    store, _pipeline, researcher = _open(tmp_path, llm, [_field("a", dataset="ds")], {"id": "ds"})
    try:
        assert researcher.annotations("ds") == {}
        assert not (tmp_path / "cache" / "annotations" / "ds.json").exists()
        llm.replies.append('{"fields": []}')
        assert researcher.annotations("ds") == {}
        assert len(llm.calls) == 2
        assert researcher.annotations("missing") == {}
        assert len(llm.calls) == 2
    finally:
        store.close()


def test_signal_fields_keep_unannotated_and_signal_candidates_in_catalog_order(tmp_path):
    fields = [_field(name, dataset="ds") for name in ("s1", "s2", "s3", "s4")]
    llm = FakeLLM(
        [
            json.dumps(
                {
                    "fields": [
                        _ann("s1", concept="one"),
                        _ann("s2", signal_candidate=False),
                        _ann("s4", signal_candidate=True),
                    ]
                }
            )
        ]
    )
    store, _pipeline, researcher = _open(tmp_path, llm, fields, {"id": "ds"})
    try:
        assert [field["id"] for field in researcher.signal_fields("ds")] == ["s1", "s3", "s4"]
        assert [field["id"] for field in researcher.signal_fields("ds", limit=2)] == ["s1", "s3"]
        assert researcher.signal_fields("ds", limit=0) == []
        assert len(llm.calls) == 1
    finally:
        store.close()


def test_normalized_probes_only_cap_normalized_matrix_amounts(tmp_path):
    fields = [
        _field("amt"),
        _field("quiet"),
        _field("cnt"),
        _field("vol"),
        _field("ratio_f"),
        _field("assets_norm"),
        _field("vec_amt", "VECTOR"),
        _field("bare"),
    ]
    llm = FakeLLM(
        [
            json.dumps(
                {
                    "fields": [
                        _ann("amt", unit="currency_amount", normalizer="cap"),
                        _ann("quiet", unit="count", normalizer="cap", signal_candidate=False),
                        _ann("cnt", unit="count", normalizer="cap"),
                        _ann("vol", unit="volume", normalizer="cap"),
                        _ann("ratio_f", unit="ratio", normalizer="cap"),
                        _ann("assets_norm", unit="currency_amount", normalizer="assets"),
                        _ann("vec_amt", unit="currency_amount", normalizer="cap"),
                    ]
                }
            )
        ]
    )
    store, pipeline, researcher = _open(tmp_path, llm, fields, {"id": DATASET})
    try:
        probes = researcher.normalized_probes(DATASET)
        assert probes == [
            Candidate(
                expr=f"rank(winsorize(ts_backfill({fid} / cap, 120), std=4))",
                stage=1,
                origin="llm_norm",
                family="llm:normalized_by_cap",
                fields=(fid,),
            )
            for fid in ("amt", "quiet", "cnt", "vol")
        ]
        for probe in probes:
            assert pipeline.validator.validate(probe.expr).ok
        assert researcher.normalized_probes(DATASET) == probes
        assert len(llm.calls) == 1
    finally:
        store.close()


def _propose_fields():
    return [
        _field("sales", coverage=0.91),
        _field("mystery", coverage=0.55),
        _field("assets_f", coverage=0.8),
        _field("ebit", coverage=0.7),
        _field("count_f", coverage=0.6),
        _field("vol_f", coverage=0.5),
        _field("vec_f", "VECTOR", coverage=0.4),
        _field("dated", coverage=0.3),
    ]


def _propose_annotations():
    return json.dumps(
        {
            "fields": [
                _ann("sales", concept="Net sales", unit="currency_amount", normalizer="cap", direction="positive"),
                _ann("assets_f", concept="Assets", unit="currency_amount", normalizer="assets"),
                _ann("ebit", concept="EBIT", unit="ratio", normalizer="none"),
                _ann("count_f", concept="Count", unit="count", normalizer="cap"),
                _ann("vol_f", concept="Volume", unit="volume", normalizer="cap"),
                _ann("vec_f", concept="Vector", unit="score", normalizer="none"),
                _ann("dated", concept="Fiscal date", unit="date", signal_candidate=False, normalizer="none"),
            ]
        }
    )


def _hypotheses():
    return json.dumps(
        {
            "hypotheses": [
                {
                    "name": "Earnings drift",
                    "rationale": "revisions",
                    "template": CURRENCY,
                    "slots": {"X": {"units": ["currency_amount"], "types": ["MATRIX"]}},
                    "expected_sign": "positive",
                    "settings": {"neutralization": "SECTOR", "decay": 8, "truncation": 0.05, "pasteurization": "ON"},
                },
                {
                    "name": "Vector level",
                    "template": VECTOR,
                    "slots": {"X": {"types": ["VECTOR"]}},
                    "settings": {"decay": 2},
                },
                {"name": "broken", "template": BROKEN, "slots": {"X": {"types": ["MATRIX"]}}},
                {
                    "name": "two slots",
                    "template": MULTI,
                    "slots": {
                        "X": {"units": ["currency_amount"], "types": ["MATRIX"]},
                        "Y": {"units": ["ratio"], "types": ["MATRIX"]},
                    },
                },
                {"name": "slot y", "template": ONLY_Y, "slots": {"Y": {"types": ["MATRIX"]}}},
            ]
        }
    )


def _failure_checks(index):
    checks = []
    if index < 9:
        checks.append({"name": f"C{index:02d}", "result": "FAIL", "value": index, "limit": 1})
    if index < 3:
        checks.append({"name": "REPEATED", "result": "FAIL", "value": 1, "limit": 1})
    if index < 2:
        checks.append({"name": "ERR_CHECK", "result": "ERROR", "value": 1, "limit": 1})
    if index == 0:
        checks.append({"name": "CLUSTER_TEST", "result": "ERROR", "value": 1, "limit": 1})
        checks.append({"name": "LOW_SHARPE", "result": "PASS", "value": 1, "limit": 1})
    if not checks:
        checks.append({"name": "LOW_SHARPE", "result": "PASS", "value": 1, "limit": 1})
    return checks


def test_propose_templates_enqueues_single_slot_and_records_rejections(tmp_path):
    description = "D" * 600
    dataset = {
        "id": DATASET,
        "name": "Fundamentals",
        "description": description,
        "category": {"id": "fundamental", "name": "Fundamental"},
    }
    llm = FakeLLM([_propose_annotations(), _hypotheses()])
    store, pipeline, researcher = _open(
        tmp_path,
        llm,
        _propose_fields(),
        dataset,
        max_template_fields=2,
        settings={"region": "USA", "universe": "TOP500", "delay": 1},
    )
    try:
        settings = pipeline.base_settings()
        sharpes = [-3.0, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.05]
        for index, sharpe in enumerate(sharpes):
            _done(
                store,
                settings,
                expr=f"leader-{index}",
                expr_hash=f"hash-{index}",
                sharpe=sharpe,
                checks=_failure_checks(index),
            )
        _done(
            store,
            settings,
            expr="other-dataset",
            expr_hash="hash-other",
            sharpe=9.0,
            dataset_id="other",
            checks=[{"name": "OTHER_DS", "result": "FAIL", "value": 1, "limit": 1}],
        )
        store.add_candidate("pending-expr", settings, expr_hash="hash-pending", dataset_id=DATASET, fields=["sales"])
        enqueued = researcher.propose_templates(DATASET)
        assert enqueued == 3
        assert len(llm.calls) == 2
        context = _payload(llm.calls[1])
        assert context["region"] == "USA"
        assert context["universe"] == "TOP500"
        assert context["delay"] == 1
        assert context["dataset"] == {
            "id": DATASET,
            "name": "Fundamentals",
            "description": "D" * 500,
            "category": "fundamental",
        }
        assert len(description) == 600
        assert [field["id"] for field in context["fields"]] == ["sales", "assets_f", "ebit", "count_f", "vol_f", "vec_f"]
        assert context["fields"][0]["concept"] == "Net sales"
        assert context["fields"][0]["unit"] == "currency_amount"
        assert context["fields"][0]["coverage"] == 0.91
        assert set(context["fields"][0]) == {
            "id",
            "type",
            "coverage",
            "concept",
            "unit",
            "update_frequency",
            "direction",
        }
        assert [row["sharpe"] for row in context["leaderboard"]] == sharpes[:10]
        assert [row["expr"] for row in context["leaderboard"]] == [f"leader-{index}" for index in range(10)]
        assert context["leaderboard"][0]["fitness"] == 0.4
        assert context["leaderboard"][0]["turnover"] == 0.15
        assert context["failures"] == ["REPEATED", "ERR_CHECK", "C00", "C01", "C02", "C03", "C04", "C05"]
        assert "CLUSTER_TEST" not in context["failures"]
        assert "LOW_SHARPE" not in context["failures"]
        assert "OTHER_DS" not in context["failures"]
        assert "C06" not in context["failures"]
        assert context["operators"] == sorted(signature_names())
        rules = context["rules"]
        assert "slot X only" in rules
        assert "2-6 operators" in rules
        assert "20-252" in rules
        assert "winsorize(ts_backfill(X, 120), std=4)" in rules
        assert "vec_avg" in rules and "vec_sum" in rules
        rows = store.query("SELECT * FROM experiments WHERE origin = 'llm' ORDER BY id ASC")
        assert len(rows) == 3
        exprs = {row["fields"][0]: row for row in rows}
        assert set(exprs) == {"sales", "mystery", "vec_f"}
        sales = exprs["sales"]
        assert sales["expr"] == pipeline.validator.validate(to_source(substitute(CURRENCY, {"X": "sales"}))).canonical
        assert sales["stage"] == 1
        assert sales["family"] == "llm:earnings_drift"
        assert sales["priority"] == 40.0
        assert sales["dataset_id"] == DATASET
        assert sales["parent_id"] is None
        assert sales["settings"]["neutralization"] == "SECTOR"
        assert sales["settings"]["decay"] == 8
        assert sales["settings"]["truncation"] == 0.05
        assert sales["settings"]["pasteurization"] == "ON"
        assert sales["settings"]["universe"] == "TOP500"
        assert exprs["mystery"]["family"] == "llm:earnings_drift"
        assert exprs["vec_f"]["family"] == "llm:vector_level"
        assert exprs["vec_f"]["settings"]["decay"] == 2
        assert exprs["vec_f"]["settings"]["neutralization"] == "SUBINDUSTRY"
        assert "ebit" not in exprs and "assets_f" not in exprs
        summary = store.kv_get(f"llm_hypotheses:{DATASET}")
        assert summary["enqueued"] == 3
        assert summary["accepted"] == [
            {"name": "Earnings drift", "template": CURRENCY},
            {"name": "Vector level", "template": VECTOR},
        ]
        rejected = {item["template"]: item["reason"] for item in summary["rejected"]}
        assert "expects 2 arguments" in rejected[BROKEN]
        assert rejected[MULTI] == "multi-slot templates are not supported"
        assert rejected[ONLY_Y] == "multi-slot templates are not supported"
    finally:
        store.close()


def _repair_row(store, pipeline, *, expr, expr_hash, sharpe, checks, stage=2, stats=None):
    return _done(
        store,
        pipeline.base_settings(),
        expr=expr,
        expr_hash=expr_hash,
        sharpe=sharpe,
        checks=checks,
        stage=stage,
        stats=stats,
    )


def _repair_payload(*exprs):
    return json.dumps(
        {
            "repairs": [
                {
                    "expr": expr,
                    "settings": {"decay": 12, "neutralization": "INDUSTRY", "truncation": 0.05, "pasteurization": "OFF"},
                    "reason": "smooth",
                }
                for expr in exprs
            ]
            + [{"expr": "ts_rank(sales)", "reason": "missing window"}]
        }
    )


def test_wants_repair_requires_done_near_miss_at_stage_two(tmp_path):
    llm = FakeLLM()
    store, pipeline, researcher = _open(tmp_path, llm, [_field("sales")], {"id": DATASET})
    try:
        threshold = pipeline.config.thresholds.refine_stage_sharpe
        base = {
            "id": 7,
            "status": "done",
            "is_pass": 0,
            "sharpe": threshold,
            "fitness": 0.8,
            "region": "USA",
            "stage": 2,
        }
        assert researcher.wants_repair(base)
        assert not researcher.wants_repair({**base, "status": "running"})
        assert not researcher.wants_repair({**base, "is_pass": 1})
        assert not researcher.wants_repair({**base, "stage": 1})
        assert not researcher.wants_repair({**base, "stage": None})
        assert not researcher.wants_repair({**base, "sharpe": threshold - 0.01})
        assert researcher.wants_repair({**base, "sharpe": -1.6, "fitness": -0.4})
        assert not researcher.wants_repair({**base, "sharpe": -2.0, "fitness": -1.0, "region": "CHN"})
        store.kv_set("llm_repaired:7", True)
        assert not researcher.wants_repair(base)
        assert llm.calls == []
    finally:
        store.close()


def test_repair_enqueues_urgent_stage_three_and_rate_limits(tmp_path):
    checks = [
        {"name": "LOW_SHARPE", "result": "PASS", "value": 1.4, "limit": 1.25},
        {"name": "LOW_FITNESS", "result": "FAIL", "value": 0.4, "limit": 1.0},
        {"name": "CLUSTER_TEST", "result": "ERROR", "value": 0, "limit": 1},
        {"name": "HIGH_TURNOVER", "result": "ERROR", "value": 0.8, "limit": 0.7},
        {"name": "LOW_2Y_SHARPE", "result": "WARNING", "value": 0.2, "limit": 1.0},
    ]
    now = {"t": 1000.0}
    llm = FakeLLM(
        [
            _repair_payload("ts_decay_linear(rank(sales), 10)", "ts_mean(rank(sales), 5)"),
            json.dumps({"repairs": [{"expr": "ts_mean(rank(sales), 22)", "reason": "later"}]}),
        ]
    )
    store, pipeline, researcher = _open(
        tmp_path,
        llm,
        [_field("sales")],
        {"id": DATASET},
        max_repairs_per_hour=1,
        clock=lambda: now["t"],
    )
    try:
        row = _repair_row(
            store,
            pipeline,
            expr="rank(sales)",
            expr_hash="repair-a",
            sharpe=1.4,
            checks=checks,
            stats={"fitness": 0.8, "turnover": 0.22, "returns": 0.05, "drawdown": 0.07, "margin": 0.004},
        )
        other = _repair_row(
            store,
            pipeline,
            expr="ts_rank(sales, 66)",
            expr_hash="repair-b",
            sharpe=1.5,
            checks=[{"name": "LOW_FITNESS", "result": "FAIL", "value": 0.4, "limit": 1.0}],
        )
        assert researcher.wants_repair(row)
        assert researcher.repair(row) == 2
        children = store.children_of(row["id"])
        assert len(children) == 2
        assert {child["expr"] for child in children} == {
            "ts_decay_linear(rank(sales), 10)",
            "ts_mean(rank(sales), 5)",
        }
        for child in children:
            assert child["stage"] == 3
            assert child["origin"] == "llm_repair"
            assert child["family"] == "llm_repair"
            assert child["priority"] == pytest.approx(URGENT + 1.4)
            assert child["parent_id"] == row["id"]
            assert child["dataset_id"] == DATASET
            assert child["fields"] == ["sales"]
            assert child["settings"]["decay"] == 12
            assert child["settings"]["neutralization"] == "INDUSTRY"
            assert child["settings"]["truncation"] == 0.05
            assert child["settings"]["pasteurization"] == "ON"
            assert child["settings"]["universe"] == "TOP3000"
        sent = _payload(llm.calls[0])
        assert sent["expr"] == "rank(sales)"
        assert sent["stats"]["sharpe"] == pytest.approx(1.4)
        assert sent["stats"]["fitness"] == pytest.approx(0.8)
        assert sent["stats"]["turnover"] == pytest.approx(0.22)
        assert sent["stats"]["returns"] == pytest.approx(0.05)
        assert sent["stats"]["drawdown"] == pytest.approx(0.07)
        assert sent["stats"]["margin"] == pytest.approx(0.004)
        assert sent["failing_checks"] == [
            {"name": "LOW_FITNESS", "value": 0.4, "limit": 1.0},
            {"name": "HIGH_TURNOVER", "value": 0.8, "limit": 0.7},
        ]
        assert sent["settings"]["region"] == "USA"
        assert not researcher.wants_repair(row)
        assert researcher.repair(row) == 0
        assert len(llm.calls) == 1
        assert researcher.repair(other) == 0
        assert len(llm.calls) == 1
        assert not store.kv_get(f"llm_repaired:{other['id']}")
        assert researcher.wants_repair(other)
        now["t"] = 1000.0 + 3600.0
        assert researcher.repair(other) == 1
        assert len(llm.calls) == 2
        assert store.children_of(other["id"])[0]["expr"] == "ts_mean(rank(sales), 22)"
    finally:
        store.close()


def test_repair_flips_negative_signals_before_asking(tmp_path):
    llm = FakeLLM([json.dumps({"repairs": [{"expr": "ts_decay_linear(-ts_rank(sales, 66), 10)", "reason": "flip"}]})])
    store, pipeline, researcher = _open(tmp_path, llm, [_field("sales")], {"id": DATASET})
    try:
        row = _repair_row(
            store,
            pipeline,
            expr="ts_rank(sales, 66)",
            expr_hash="repair-neg",
            sharpe=-1.6,
            checks=[{"name": "LOW_FITNESS", "result": "FAIL", "value": 0.4, "limit": 1.0}],
            stats={"fitness": -0.4, "returns": -0.08, "turnover": 0.2, "drawdown": 0.05, "margin": 0.003},
        )
        assert researcher.wants_repair(row)
        assert researcher.repair(row) == 1
        sent = _payload(llm.calls[0])
        assert sent["expr"] == "-ts_rank(sales, 66)"
        assert sent["stats"]["sharpe"] == pytest.approx(1.6)
        assert sent["stats"]["fitness"] == pytest.approx(0.4)
        assert sent["stats"]["returns"] == pytest.approx(0.08)
        assert sent["stats"]["turnover"] == pytest.approx(0.2)
        assert sent["stats"]["drawdown"] == pytest.approx(0.05)
        assert sent["stats"]["margin"] == pytest.approx(0.003)
        child = store.children_of(row["id"])[0]
        assert child["expr"] == "ts_decay_linear(-ts_rank(sales, 66), 10)"
        assert child["priority"] == pytest.approx(URGENT + 1.6)
        assert child["stage"] == 3
    finally:
        store.close()


def test_disabled_llm_does_not_call_and_still_reads_cache(tmp_path):
    fields = [_field("sales"), _field("skip")]
    llm = FakeLLM(['{"fields": []}'], configured=False)
    store, pipeline, researcher = _open(tmp_path, llm, fields, {"id": DATASET})
    try:
        assert researcher.enabled is False
        assert researcher.annotations(DATASET) == {}
        assert researcher.propose_templates(DATASET) == 0
        row = {
            "id": 3,
            "status": "done",
            "is_pass": 0,
            "sharpe": 1.5,
            "fitness": 0.8,
            "region": "USA",
            "stage": 2,
            "expr": "rank(sales)",
            "settings": pipeline.base_settings(),
            "dataset_id": DATASET,
            "fields": ["sales"],
            "checks": [],
        }
        assert researcher.repair(row) == 0
        assert store.kv_get("llm_repaired:3") is None
        assert llm.calls == []
        path = tmp_path / "cache" / "annotations" / f"{DATASET}.json"
        path.parent.mkdir(parents=True)
        cached = {
            "sales": _ann("sales", unit="currency_amount", normalizer="cap", concept="Net sales"),
            "skip": _ann("skip", signal_candidate=False),
        }
        path.write_text(json.dumps(cached), encoding="utf-8")
        assert researcher.annotations(DATASET)["sales"]["unit"] == "currency_amount"
        assert [field["id"] for field in researcher.signal_fields(DATASET)] == ["sales"]
        probes = researcher.normalized_probes(DATASET)
        assert [probe.fields for probe in probes] == [("sales",)]
        assert llm.calls == []
    finally:
        store.close()


def test_llm_errors_return_empty_without_raising(tmp_path, caplog):
    fields = [_field(name, dataset="ds") for name in ("a", "b", "c")]
    llm = FakeLLM(
        [
            json.dumps({"fields": [_ann("a", concept="kept")]}),
            LLMError("upstream failed"),
            LLMError("hypothesis down"),
            "not json at all",
        ]
    )
    store, pipeline, researcher = _open(tmp_path, llm, fields, {"id": "ds"}, annotation_chunk=2)
    try:
        with caplog.at_level(logging.WARNING):
            partial = researcher.annotations("ds")
            assert researcher.propose_templates("nowhere") == 0
            row = _repair_row(
                store,
                pipeline,
                expr="rank(sales)",
                expr_hash="err-repair",
                sharpe=1.4,
                checks=[{"name": "LOW_FITNESS", "result": "FAIL", "value": 0.4, "limit": 1.0}],
            )
            pipeline.register_fields({"sales": "MATRIX"})
            assert researcher.repair(row) == 0
        assert list(partial) == ["a"]
        assert partial["a"]["concept"] == "kept"
        assert not (tmp_path / "cache" / "annotations" / "ds.json").exists()
        assert store.kv_get("llm_hypotheses:nowhere") is None
        assert store.children_of(row["id"]) == []
        assert store.kv_get(f"llm_repaired:{row['id']}") is True
        assert not researcher.wants_repair(row)
        assert any("annotation" in record.message for record in caplog.records)
        assert any("proposal" in record.message for record in caplog.records)
        assert any("repair" in record.message for record in caplog.records)
    finally:
        store.close()


def test_repair_slot_is_shared_across_threads(tmp_path):
    llm = FakeLLM([json.dumps({"repairs": [{"expr": "ts_mean(rank(sales), 5)", "reason": "one"}]})] * 4)
    store, pipeline, researcher = _open(
        tmp_path,
        llm,
        [_field("sales")],
        {"id": DATASET},
        max_repairs_per_hour=1,
        clock=lambda: 50.0,
    )
    try:
        rows = [
            _repair_row(
                store,
                pipeline,
                expr=f"ts_rank(sales, {20 + index})",
                expr_hash=f"thread-{index}",
                sharpe=1.4,
                checks=[{"name": "LOW_FITNESS", "result": "FAIL", "value": 0.4, "limit": 1.0}],
            )
            for index in range(4)
        ]
        results = []
        barrier = threading.Barrier(4)

        def run(row):
            barrier.wait()
            results.append(researcher.repair(row))

        threads = [threading.Thread(target=run, args=(row,)) for row in rows]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert results.count(1) == 1
        assert results.count(0) == 3
        assert len(llm.calls) == 1
    finally:
        store.close()
