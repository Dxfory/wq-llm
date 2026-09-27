import hashlib
import json
import threading

import pytest

from generation_two.brain_miner.agent_team import PLATFORM_RULES, AgentTeam
from generation_two.brain_miner.config import MinerConfig
from generation_two.brain_miner.fastexpr import negate, substitute, to_source
from generation_two.brain_miner.llm_research import LLMResearcher
from generation_two.brain_miner.pipeline import URGENT, Pipeline, effective
from generation_two.brain_miner.store import ExperimentStore

DATASET = "fundamental6"
OTHER_DS_ID = "other_ds"
PASS = "rank(close)"
NEG = "rank(returns)"
LOW = "rank(volume)"
NEAR = "ts_rank(winsorize(ts_backfill(ebit, 120), std=4), 240)"
OTHER = "ts_zscore(winsorize(ts_backfill(sales, 120), std=4), 120)"
SELF = "group_rank(ts_rank(winsorize(ts_backfill(ebit, 120), std=4), 252), sector)"
PROD = "ts_scale(winsorize(ts_backfill(sales, 120), std=4), 180)"
OTHER_DS = "ts_rank(winsorize(ts_backfill(ocf, 120), std=4), 66)"
DEEP = (
    "group_neutralize(group_zscore(ts_zscore(winsorize(ts_backfill(abs(ebit), 120), std=4), 66), industry), sector)"
)
DEEP_BLEND = f"rank({DEEP}) + 0.25 * rank({OTHER})"
CASH = "group_rank(ts_rank(winsorize(ts_backfill(X, 120), std=4), 252), industry)"
SIGN = "ts_rank(winsorize(ts_backfill(X, 120), std=4), 66)"
PLAIN = "ts_zscore(winsorize(ts_backfill(X, 120), std=4), 66)"
BAD = "not_an_op(X, 5)"
MULTI = "ts_rank(winsorize(ts_backfill(X, 120), std=4), 20) + ts_zscore(Y, 60)"
TRANSFER = "ts_rank(winsorize(ts_backfill(X, 120), std=4), 189)"
MEMO = """## What works
- MEMO_TOKEN_ALPHA cash conversion on ratios

## Crowded / avoid
- fundamental6 balance-sheet ts_rank

## Next experiments
- transfer operating cash

## Parameter insights
- decay 4 to 8 holds turnover under 15%
"""
LONG_MEMO = (
    "## What works\nMEMO_TOKEN_BETA\n\n"
    "## Crowded / avoid\navoid\n\n"
    "## Next experiments\nnext\n\n"
    "## Parameter insights\nparams\n"
    + ("y" * 5000)
)
SECTIONS = ("What works", "Crowded / avoid", "Next experiments", "Parameter insights")


class Clock:
    def __init__(self):
        self.value = 1000.0

    def __call__(self):
        self.value += 0.25
        return self.value


class RoleBackend:
    def __init__(self, replies, *, configured=True):
        self.replies = {key: list(value) for key, value in replies.items()}
        self.calls = []
        self.configured = configured

    def is_configured(self):
        return self.configured

    def chat(self, messages, json_mode=True, **kwargs):
        blob = "\n".join(message.get("content", "") for message in messages)
        if "You annotate WorldQuant" in blob:
            raise AssertionError("annotation call")
        role = "unknown"
        for name in ("RESEARCHER", "CRITIC", "EVOLUTION", "RESCUE", "MEMO"):
            if f"ROLE: {name}" in blob:
                role = name
                break
        self.calls.append({"role": role, "messages": messages, "json_mode": json_mode, "kwargs": kwargs})
        if role == "unknown":
            raise AssertionError("missing role marker")
        queue = self.replies.get(role.lower())
        if not queue:
            raise AssertionError(f"no reply queued for {role}")
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class StaticBackend:
    def __init__(self, reply, *, configured=True):
        self.reply = reply
        self.configured = configured
        self.calls = []

    def is_configured(self):
        return self.configured

    def chat(self, messages, json_mode=True, **kwargs):
        self.calls.append({"messages": messages, "json_mode": json_mode, "kwargs": kwargs})
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply


class Narrow:
    def __init__(self, backend):
        self.backend = backend

    def is_configured(self):
        return self.backend.is_configured()

    def chat(self, messages, json_mode=True):
        return self.backend.chat(messages, json_mode=json_mode)


class Proxy:
    def __init__(self, inner):
        self.inner = inner
        self.attempts = []

    def is_configured(self):
        return self.inner.is_configured()

    def chat(self, *args, **kwargs):
        self.attempts.append(dict(kwargs))
        return self.inner.chat(*args, **kwargs)


class FakeCatalog:
    def __init__(self, datasets, fields):
        self._datasets = {row["id"]: row for row in datasets}
        self._fields = list(fields)

    def dataset(self, dataset_id):
        raw = self._datasets.get(dataset_id)
        return dict(raw) if raw else None

    def usable_fields(self, dataset_id, min_coverage=0.3, limit=None):
        rows = [
            row
            for row in self._fields
            if row.get("dataset") == dataset_id and float(row.get("coverage") or 0) >= min_coverage
        ]
        return rows[:limit] if limit else list(rows)

    def field_types(self, dataset_ids=None):
        rows = self._fields
        if dataset_ids is not None:
            allowed = set(dataset_ids)
            rows = [row for row in rows if row.get("dataset") in allowed]
        return {row["id"]: row["type"] for row in rows}

    def cached_dataset_ids(self):
        return sorted({row["dataset"] for row in self._fields})


def _field(fid, type_="MATRIX", dataset=DATASET, coverage=0.9):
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


def _catalog():
    datasets = [
        {
            "id": DATASET,
            "name": "Fundamentals",
            "description": "D" * 600,
            "category": {"id": "fundamental", "name": "Fundamental"},
        },
        {"id": OTHER_DS_ID, "name": "Other", "description": "operating cash", "category": "fundamental"},
        {"id": "no_ann_ds", "name": "Hidden", "description": "no cache", "category": "other"},
    ]
    fields = [
        _field("sales"),
        _field("ebit"),
        _field("vec_f", "VECTOR"),
        _field("dated"),
        _field("ocf", dataset=OTHER_DS_ID),
        _field("ocf_b", dataset=OTHER_DS_ID),
        _field("secret_field", dataset="no_ann_ds"),
    ]
    return FakeCatalog(datasets, fields)


def _write_caches(cache_dir):
    fundamental = {
        "sales": _ann("sales", concept="Net sales", unit="currency_amount", normalizer="cap"),
        "ebit": _ann("ebit", concept="EBIT concept", unit="ratio"),
        "vec_f": _ann("vec_f", concept="vector score", unit="score"),
        "dated": _ann("dated", concept="fiscal date", unit="date", signal_candidate=False),
    }
    other = {"ocf": _ann("ocf", concept="OCF_CONCEPT_TOKEN", unit="ratio")}
    for dataset_id, payload in ((DATASET, fundamental), (OTHER_DS_ID, other)):
        path = cache_dir / "annotations" / f"{dataset_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")


def _team(tmp_path, backend, *, cap=24, with_researcher=True):
    config = MinerConfig(data_dir=tmp_path / "minerdata")
    store = ExperimentStore(config.db_path)
    catalog = _catalog()
    pipeline = Pipeline(store, config, catalog=catalog)
    cache = tmp_path / ("cache" if with_researcher else "agent_cache")
    _write_caches(cache)
    clock = Clock()
    researcher = None
    if with_researcher:
        researcher = LLMResearcher(backend, store, pipeline, catalog, cache_dir=cache, clock=clock)
    team = AgentTeam(
        backend,
        store,
        pipeline,
        catalog,
        researcher,
        memo_path=tmp_path / "memo.md",
        max_candidates_per_call=cap,
        clock=clock,
    )
    return store, pipeline, team


def _idea(name, template, *, sign="positive", types=("MATRIX",), units=(), settings=None, rationale=None):
    return {
        "name": name,
        "rationale": rationale or name,
        "template": template,
        "expected_sign": sign,
        "slot_types": list(types),
        "slot_units": list(units),
        "settings": settings or {"neutralization": "SECTOR", "decay": 4, "truncation": 0.05},
    }


def _finish(
    store,
    settings,
    *,
    expr,
    sharpe,
    dataset_id=DATASET,
    fields=None,
    checks=None,
    stage=2,
    origin="probe",
    meta=None,
    submit=None,
    fitness=0.5,
    turnover=0.25,
):
    digest = hashlib.sha1(f"{expr}|{dataset_id}|{stage}|{sharpe}|{origin}".encode()).hexdigest()
    exp_id = store.add_candidate(
        expr,
        settings,
        expr_hash=digest,
        stage=stage,
        family="seed",
        dataset_id=dataset_id,
        fields=fields or ["ebit"],
        origin=origin,
        meta=meta,
    )
    assert exp_id is not None
    row = store.record_result(
        exp_id,
        alpha_id=f"A{exp_id}",
        is_stats={
            "sharpe": sharpe,
            "fitness": fitness,
            "turnover": turnover,
            "returns": 0.04,
            "drawdown": 0.03,
            "margin": 0.001,
            "longCount": 400,
            "shortCount": 380,
        },
        checks=checks
        if checks is not None
        else [{"name": "LOW_SHARPE", "result": "FAIL", "value": sharpe, "limit": 1.58}],
    )
    if submit is not None:
        row = store.record_submit_check(exp_id, submit)
    return row


def _pass_checks(sharpe):
    return [{"name": "LOW_SHARPE", "result": "PASS", "value": sharpe, "limit": 1.58}]


def _fail_checks(sharpe):
    return [{"name": "LOW_SHARPE", "result": "FAIL", "value": sharpe, "limit": 1.58}]


def _user(call):
    return json.loads(call["messages"][1]["content"])


def _blob(call):
    return "\n".join(message["content"] for message in call["messages"])


def _by_role(backend, role):
    return [call for call in backend.calls if call["role"] == role]


def _seed(store, settings):
    rows = {
        "pass": _finish(
            store,
            settings,
            expr=PASS,
            sharpe=2.0,
            fields=["close"],
            checks=_pass_checks(2.0),
            fitness=1.2,
            submit=[
                {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.5, "limit": 0.7},
                {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.25, "limit": 0.7},
            ],
        ),
        "self": _finish(
            store,
            settings,
            expr=SELF,
            sharpe=1.8,
            fields=["ebit"],
            stage=4,
            checks=_pass_checks(1.8),
            meta={
                "yearly": {"2022": {"sharpe": 0.4, "returns": -0.01}},
                "self_corr_peers": [
                    {"id": "PEER1", "name": None, "correlation": 0.81, "sharpe": 1.9, "fitness": 1.1, "turnover": 0.1},
                    {"id": "PEER2", "name": "far", "correlation": 0.55, "sharpe": 2.5, "fitness": 1.4, "turnover": 0.2},
                ],
            },
            submit=[{"name": "SELF_CORRELATION", "result": "FAIL", "value": 0.81, "limit": 0.7}],
        ),
        "near": _finish(store, settings, expr=NEAR, sharpe=1.6, fields=["ebit"], stage=2, checks=_fail_checks(1.6)),
        "prod": _finish(
            store,
            settings,
            expr=PROD,
            sharpe=1.55,
            fields=["sales"],
            stage=3,
            checks=_pass_checks(1.55),
            submit=[{"name": "PROD_CORRELATION", "result": "FAIL", "value": 0.8, "limit": 0.7}],
        ),
        "neg": _finish(store, settings, expr=NEG, sharpe=-1.5, fields=["returns"], checks=_fail_checks(-1.5)),
        "other_ds": _finish(
            store,
            settings,
            expr=OTHER_DS,
            sharpe=1.2,
            dataset_id=OTHER_DS_ID,
            fields=["ocf"],
            checks=_fail_checks(1.2),
        ),
        "other": _finish(store, settings, expr=OTHER, sharpe=1.1, fields=["sales"], checks=_fail_checks(1.1)),
        "low": _finish(store, settings, expr=LOW, sharpe=0.2, fields=["volume"], checks=_fail_checks(0.2)),
    }
    child_id = store.add_candidate(
        "CHILD_TRIED_SELF_991",
        settings,
        expr_hash="child-self",
        stage=3,
        family="refine:tried",
        dataset_id=DATASET,
        fields=["ebit"],
        parent_id=rows["self"]["id"],
        origin="refine",
    )
    assert child_id is not None
    store.record_result(
        child_id,
        alpha_id="ACHILD",
        is_stats={
            "sharpe": 0.4,
            "fitness": 0.2,
            "turnover": 0.25,
            "returns": 0.01,
            "drawdown": 0.02,
            "margin": 0.001,
            "longCount": 100,
            "shortCount": 90,
        },
        checks=_fail_checks(0.4),
    )
    return rows


def _research_backend():
    hypotheses = [
        _idea("cash conversion", CASH, units=["ratio"], settings={"neutralization": "SECTOR", "decay": 4, "truncation": 0.05}),
        _idea(
            "sign flip",
            SIGN,
            sign="negative",
            units=["currency_amount"],
            settings={"neutralization": "INDUSTRY", "decay": 9, "truncation": 0.04},
        ),
        _idea("plain reversal", PLAIN, units=["currency_amount"]),
        _idea("bad op", BAD, units=[]),
        _idea("two slots", MULTI),
    ]
    reviews = [
        {"name": "cash conversion", "score": 8, "verdict": "approve", "reasons": "fresh cash mechanism", "risks": ["coverage"]},
        {"name": "sign flip", "score": 6, "verdict": "approve", "reasons": "inverse accrual", "risks": []},
        {"name": "plain reversal", "score": 2, "verdict": "reject", "reasons": "crowded reversal", "risks": ["prod correlation"]},
        {"name": "bad op", "score": 9, "verdict": "approve", "reasons": "looks fine", "risks": []},
    ]
    plan = {
        "transfers": [
            {
                "template": TRANSFER,
                "target_dataset": OTHER_DS_ID,
                "fields": ["ocf", "missing_field"],
                "rationale": "transfer cash",
                "settings": {"neutralization": "INDUSTRY", "decay": 8, "truncation": 0.06},
            },
            {"template": "nope(X)", "target_dataset": OTHER_DS_ID, "fields": ["ocf"], "rationale": "bad", "settings": {}},
        ],
        "blends": [
            {"a_expr": NEAR, "b_expr": OTHER, "weight": 0.1, "rationale": "decorrelate"},
            {"a_expr": "not_a_real_field_zz", "b_expr": OTHER, "weight": 0.2, "rationale": "bad"},
        ],
        "mutations": [
            {"expr": f"ts_mean({NEAR}, 22)", "settings": {"decay": 12}, "rationale": "smooth near miss"},
            {"expr": f"ts_decay_linear({OTHER}, 10)", "settings": {"decay": 5}, "rationale": "slower"},
            {"expr": "nope(ebit)", "settings": {}, "rationale": "bad"},
        ],
    }
    self_repairs = [{"expr": DEEP_BLEND, "settings": {"decay": 10}, "rationale": "decorrelate"}]
    self_repairs.extend(
        {"expr": f"ts_mean({SELF}, {window})", "settings": {"decay": 11}, "rationale": "smooth"}
        for window in (10, 20, 30, 40, 60, 90)
    )
    return RoleBackend(
        {
            "memo": [json.dumps({"memo": MEMO}), json.dumps({"memo": LONG_MEMO})],
            "researcher": [json.dumps({"hypotheses": hypotheses})],
            "critic": [json.dumps({"reviews": reviews})],
            "evolution": [json.dumps(plan)],
            "rescue": [
                json.dumps({"repairs": self_repairs}),
                json.dumps(
                    {
                        "repairs": [
                            {
                                "expr": f"ts_decay_linear({NEAR}, 15)",
                                "settings": {"neutralization": "INDUSTRY", "decay": 8},
                                "rationale": "slower near miss",
                            }
                        ]
                    }
                ),
                json.dumps(
                    {"repairs": [{"expr": f"ts_mean({PROD}, 25)", "settings": {"decay": 9}, "rationale": "smooth prod"}]}
                ),
            ],
        }
    )


def test_research_evolve_rescue_memo_and_stats(tmp_path):
    for phrase in ("IS Sharpe >= 1.58", "1.1x", "fundamental6-style", "vec_avg", "Max 8 operators", "0.77"):
        assert phrase in PLATFORM_RULES
    backend = _research_backend()
    store, pipeline, team = _team(tmp_path, backend)
    try:
        settings = pipeline.base_settings()
        rows = _seed(store, settings)
        store.kv_set("crowded:USA:crowded_alpha_field", True)
        store.kv_set("prod_correlation:USA:crowded_alpha_field", 0.91)
        store.kv_set("self_correlation:USA:ebit", 0.71)
        store.kv_set("submitted_alphas", ["SUBMITTED_THEME_QQ"])

        assert team.memo_text() == ""
        crowded = team.crowded_summary()
        assert any(item["field"] == "crowded_alpha_field" and item["value"] is True for item in crowded["crowded_fields"])
        assert any(
            item["field"] == "crowded_alpha_field" and item["value"] == pytest.approx(0.91)
            for item in crowded["prod_correlation"]
        )
        assert team.submitted_themes() == ["SUBMITTED_THEME_QQ"]
        board = team.leaderboard(3)
        assert [row["expr"] for row in board] == [PASS, SELF, NEAR]
        assert set(board[0]) == {"expr", "sharpe", "fitness", "turnover", "fail_names", "prod_corr", "self_corr"}
        assert board[0]["fail_names"] == ""
        assert board[0]["fitness"] == pytest.approx(1.2)
        assert board[0]["turnover"] == pytest.approx(0.25)
        assert board[0]["prod_corr"] == pytest.approx(0.25)
        assert board[0]["self_corr"] == pytest.approx(0.5)
        assert [row["expr"] for row in team.leaderboard(5, OTHER_DS_ID)] == [OTHER_DS]
        misses = team.near_misses(10)
        assert [row["expr"] for row in misses] == [SELF, NEAR, PROD, NEG]
        neg = next(row for row in misses if row["expr"] == NEG)
        assert neg["sharpe"] == pytest.approx(-1.5)
        assert neg["effective_sharpe"] == pytest.approx(1.5)
        assert team.wants_rescue(rows["neg"]) is True
        assert team.wants_rescue(rows["pass"]) is False
        assert team.wants_rescue(rows["other"]) is False
        assert team.wants_rescue(rows["low"]) is False
        assert team.wants_rescue(rows["self"]) is True
        assert team.wants_rescue(rows["near"]) is True
        assert team.wants_rescue(rows["prod"]) is True

        memo = team.update_memo()
        assert memo == (tmp_path / "memo.md").read_text(encoding="utf-8")
        assert len(memo) <= 4000
        for section in SECTIONS:
            assert section in memo
        assert "MEMO_TOKEN_ALPHA" in memo
        assert list(tmp_path.glob(".memo-*")) == []
        first_memo = _user(_by_role(backend, "MEMO")[0])
        assert first_memo["previous_memo"] == ""
        assert "MEMO_TOKEN_ALPHA" not in _blob(_by_role(backend, "MEMO")[0])
        assert any(item["name"] == "probe" and item["is_pass"] >= 1 for item in first_memo["by_origin"])
        assert any(item["dataset_id"] == DATASET for item in first_memo["top_datasets"])

        assert team.research_dataset(DATASET) == 2
        research = _by_role(backend, "RESEARCHER")[0]
        research_user = _user(research)
        assert research_user["dataset"]["description"] == "D" * 500
        assert research_user["dataset"]["category"] == "fundamental"
        assert "MEMO_TOKEN_ALPHA" in research_user["memo"]
        assert "SUBMITTED_THEME_QQ" in research_user["submitted_themes"]
        assert any(item["field"] == "crowded_alpha_field" for item in research_user["crowded"]["crowded_fields"])
        assert any(field["id"] == "ebit" and field["concept"] == "EBIT concept" for field in research_user["fields"])
        assert all(field["id"] != "dated" for field in research_user["fields"])
        critic = _by_role(backend, "CRITIC")[0]
        critic_names = [item["name"] for item in _user(critic)["hypotheses"]]
        assert critic_names == ["cash conversion", "sign flip", "plain reversal", "bad op"]
        assert "two slots" not in critic_names
        for word in ("novelty", "economic", "turnover", "coverage", "unit"):
            assert word in _blob(critic)
        llm_rows = store.query("SELECT * FROM experiments WHERE origin = 'llm' ORDER BY id ASC")
        assert len(llm_rows) == 2
        by_family = {row["family"]: row for row in llm_rows}
        cash = by_family["llm:cash_conversion"]
        signed = by_family["llm:sign_flip"]
        assert cash["priority"] == 80
        assert signed["priority"] == 70
        assert cash["stage"] == 1 and signed["stage"] == 1
        assert cash["dataset_id"] == DATASET and cash["fields"] == ["ebit"]
        assert signed["fields"] == ["sales"]
        assert cash["settings"]["neutralization"] == "SECTOR"
        assert cash["settings"]["decay"] == 4
        assert cash["settings"]["truncation"] == pytest.approx(0.05)
        assert cash["settings"]["universe"] == "TOP3000"
        assert signed["settings"]["decay"] == 9
        assert signed["settings"]["neutralization"] == "INDUSTRY"
        cash_expr = to_source(substitute(CASH, {"X": "ebit"}))
        sign_expr = negate(to_source(substitute(SIGN, {"X": "sales"})))
        assert cash["expr"] == pipeline.validator.validate(cash_expr).canonical
        assert signed["expr"] == pipeline.validator.validate(sign_expr).canonical
        assert signed["expr"].startswith("-")
        plain_expr = pipeline.validator.validate(to_source(substitute(PLAIN, {"X": "sales"}))).canonical
        assert plain_expr not in {row["expr"] for row in llm_rows}
        summary = store.kv_get(f"agent_research:{DATASET}")
        assert summary["enqueued"] == 2
        assert {item["name"]: item["score"] for item in summary["approved"]} == {"cash conversion": 8, "sign flip": 6}
        rejected = {item["name"]: item for item in summary["rejected"]}
        assert rejected["plain reversal"]["score"] == 2
        assert "unknown operator" in rejected["bad op"]["reason"]
        assert rejected["bad op"]["score"] == 9
        assert "single slot" in rejected["two slots"]["reason"]

        assert team.evolve() == 4
        evolution = _user(_by_role(backend, "EVOLUTION")[0])
        assert "MEMO_TOKEN_ALPHA" in evolution["memo"]
        briefs = {item["id"]: item["fields"] for item in evolution["datasets"]}
        assert briefs["no_ann_ds"] == []
        assert any(field["id"] == "ocf" and field["concept"] == "OCF_CONCEPT_TOKEN" for field in briefs[OTHER_DS_ID])
        assert "dated" not in {field["id"] for field in briefs[DATASET]}
        assert "secret_field" not in _blob(_by_role(backend, "EVOLUTION")[0])
        evolved = store.query("SELECT * FROM experiments WHERE origin = 'llm_evolve' ORDER BY id ASC")
        assert len(evolved) == 4
        families = {row["family"] for row in evolved}
        assert families == {"llm_evolve:transfer", "llm_evolve:blend", "llm_evolve:mutation"}
        transfer = next(row for row in evolved if row["family"] == "llm_evolve:transfer")
        blend = next(row for row in evolved if row["family"] == "llm_evolve:blend")
        mutations = [row for row in evolved if row["family"] == "llm_evolve:mutation"]
        assert transfer["stage"] == 1 and transfer["priority"] == 60 and transfer["dataset_id"] == OTHER_DS_ID
        assert transfer["fields"] == ["ocf"]
        assert transfer["settings"]["neutralization"] == "INDUSTRY"
        assert transfer["settings"]["decay"] == 8
        assert transfer["settings"]["truncation"] == pytest.approx(0.06)
        assert transfer["expr"] == pipeline.validator.validate(to_source(substitute(TRANSFER, {"X": "ocf"}))).canonical
        assert blend["stage"] == 4 and blend["priority"] == URGENT and blend["parent_id"] == rows["near"]["id"]
        assert blend["expr"] == pipeline.validator.validate(f"rank({NEAR}) + 0.1 * rank({OTHER})").canonical
        assert set(blend["fields"]) == {"ebit", "sales"}
        urgent = next(row for row in mutations if row["priority"] == URGENT)
        normal = next(row for row in mutations if row["priority"] == 60)
        assert urgent["stage"] == 3 and urgent["parent_id"] == rows["near"]["id"]
        assert urgent["settings"]["decay"] == 12
        assert urgent["fields"] == ["ebit"]
        assert normal["stage"] == 3 and normal["priority"] == 60 and normal["parent_id"] == rows["other"]["id"]
        assert normal["settings"]["decay"] == 5
        assert all("missing_field" not in row["expr"] and "nope(" not in row["expr"] and "not_a_real_field_zz" not in row["expr"] for row in evolved)
        evolve_summary = store.kv_get("agent_evolve:last")
        assert evolve_summary["enqueued"] == 4
        assert evolve_summary["transfers"] == 1
        assert evolve_summary["blends"] == 1
        assert evolve_summary["mutations"] == 2

        _sign, self_sharpe, _fitness = effective(rows["self"])
        assert team.rescue(rows["self"]) == 6
        self_kids = [row for row in store.children_of(rows["self"]["id"]) if row["origin"] == "llm_rescue"]
        assert len(self_kids) == 6
        assert all(row["stage"] == 4 for row in self_kids)
        assert all(row["family"] == "llm_rescue" for row in self_kids)
        assert all(row["parent_id"] == rows["self"]["id"] for row in self_kids)
        assert all(row["meta"]["rescue_of"] == rows["self"]["id"] for row in self_kids)
        assert all(row["meta"]["rescue_round"] == 1 for row in self_kids)
        assert all(row["priority"] == pytest.approx(URGENT + self_sharpe) for row in self_kids)
        checked = pipeline.validator.validate(DEEP_BLEND)
        assert checked.ok is False
        assert "too many operators" in checked.errors
        assert checked.canonical in {row["expr"] for row in self_kids}
        assert any(row["settings"]["decay"] == 11 for row in self_kids)
        assert all(", 90)" not in row["expr"] for row in self_kids)
        assert any(", 60)" in row["expr"] for row in self_kids)
        self_payload = _user(_by_role(backend, "RESCUE")[0])
        assert "1.1x" in self_payload["goal"]
        assert "decorrelat" in self_payload["goal"].lower()
        assert self_payload["target_sharpe"] == pytest.approx(2.09)
        assert "PEER1" in self_payload["goal"] and "2.09" in self_payload["goal"] and "0.81" in self_payload["goal"]
        assert [peer["id"] for peer in self_payload["self_corr_peers"]] == ["PEER1", "PEER2"]
        assert self_payload["yearly"]["2022"]["sharpe"] == pytest.approx(0.4)
        assert any(child["expr"] == "CHILD_TRIED_SELF_991" for child in self_payload["children"])
        failed = next(check for check in self_payload["failing_checks"] if check["name"] == "SELF_CORRELATION")
        assert failed["value"] == pytest.approx(0.81)
        assert failed["limit"] == pytest.approx(0.7)
        assert "ts_decay_linear smoothing" in _blob(_by_role(backend, "RESCUE")[0])
        calls_after_self = len(backend.calls)
        children_after_self = len(store.children_of(rows["self"]["id"]))
        assert team.rescue(rows["self"]) == 0
        assert len(backend.calls) == calls_after_self
        assert len(store.children_of(rows["self"]["id"])) == children_after_self
        assert team.wants_rescue(store.get(rows["self"]["id"])) is False

        _sign, near_sharpe, _fitness = effective(rows["near"])
        assert team.rescue(rows["near"]) == 1
        near_kids = [row for row in store.children_of(rows["near"]["id"]) if row["origin"] == "llm_rescue"]
        assert len(near_kids) == 1
        assert near_kids[0]["stage"] == 3
        assert near_kids[0]["priority"] == pytest.approx(URGENT + near_sharpe)
        assert near_kids[0]["settings"]["neutralization"] == "INDUSTRY"
        assert near_kids[0]["meta"]["rescue_of"] == rows["near"]["id"]
        near_payload = _user(_by_role(backend, "RESCUE")[1])
        assert "failing IS checks" in near_payload["goal"]
        assert "1.1x" not in near_payload["goal"]
        assert "orthogonal" not in near_payload["goal"]
        assert near_payload["yearly"] is None
        assert near_payload["self_corr_peers"] == [] and near_payload["target_sharpe"] is None
        assert team.rescue(rows["near"]) == 0
        assert len([row for row in store.children_of(rows["near"]["id"]) if row["origin"] == "llm_rescue"]) == 1

        assert team.rescue(rows["prod"]) == 1
        prod_payload = _user(_by_role(backend, "RESCUE")[2])
        assert "orthogonal" in prod_payload["goal"]
        assert any(item["expr"] == PASS for item in prod_payload["leaderboard"])
        assert "MEMO_TOKEN_ALPHA" in prod_payload["memo"]
        prod_kids = [row for row in store.children_of(rows["prod"]["id"]) if row["origin"] == "llm_rescue"]
        assert len(prod_kids) == 1 and prod_kids[0]["stage"] == 3

        second = team.update_memo()
        assert second == (tmp_path / "memo.md").read_text(encoding="utf-8")
        assert len(second) <= 4000
        for section in SECTIONS:
            assert section in second
        assert "MEMO_TOKEN_BETA" in second
        assert "MEMO_TOKEN_ALPHA" in _user(_by_role(backend, "MEMO")[1])["previous_memo"]
        assert list(tmp_path.glob(".memo-*")) == []

        for call in backend.calls:
            assert call["json_mode"] is True
            assert isinstance(call["kwargs"].get("json_schema"), dict)
            assert "IS Sharpe >= 1.58" in _blob(call)
            assert call["role"] != "unknown"
        assert _by_role(backend, "RESEARCHER")[0]["kwargs"]["json_schema"]["required"] == ["hypotheses"]
        assert all(not queue for queue in backend.replies.values())
        assert {call["kwargs"].get("effort") for call in _by_role(backend, "CRITIC")} == {"high"}
        assert {call["kwargs"].get("effort") for call in _by_role(backend, "MEMO")} == {"medium"}
        for role in ("RESEARCHER", "EVOLUTION", "RESCUE"):
            assert all("effort" not in call["kwargs"] for call in _by_role(backend, role))

        stats = store.kv_get("agent_stats")
        assert stats["researcher"]["calls"] >= 1 and stats["researcher"]["failures"] == 0
        assert stats["researcher"]["enqueued"] == 2 and stats["researcher"]["seconds"] >= 0
        assert stats["critic"]["calls"] >= 1 and stats["critic"]["failures"] == 0
        assert stats["evolution"]["enqueued"] == 4 and stats["evolution"]["failures"] == 0
        assert stats["rescue"]["enqueued"] == 8 and stats["rescue"]["failures"] == 0
        assert stats["memo"]["calls"] >= 2 and stats["memo"]["failures"] == 0

        round1 = _finish(
            store,
            settings,
            expr="ts_rank(winsorize(ts_backfill(ebit, 120), std=4), 210)",
            sharpe=1.7,
            checks=_fail_checks(1.7),
            meta={"rescue_of": rows["near"]["id"], "rescue_round": 1},
        )
        round2 = _finish(
            store,
            settings,
            expr="ts_rank(winsorize(ts_backfill(ebit, 120), std=4), 200)",
            sharpe=1.7,
            checks=_fail_checks(1.7),
            meta={"rescue_of": rows["near"]["id"], "rescue_round": 2},
        )
        assert team.wants_rescue(round1) is True
        assert team.wants_rescue(round2) is False
        store.kv_set(f"rescued:{round1['id']}", {"enqueued": 0, "round": 1})
        assert team.wants_rescue(round1) is False
    finally:
        store.close()


def test_evolve_caps_enqueued_candidates(tmp_path):
    plan = {
        "transfers": [
            {
                "template": TRANSFER,
                "target_dataset": OTHER_DS_ID,
                "fields": ["ocf", "ocf_b"],
                "rationale": "two fields",
                "settings": {"decay": 7},
            }
        ],
        "blends": [{"a_expr": NEAR, "b_expr": OTHER, "weight": 0.1, "rationale": "later"}],
        "mutations": [],
    }
    backend = RoleBackend({"evolution": [json.dumps(plan)]})
    store, _pipeline, team = _team(tmp_path, backend, cap=1)
    try:
        assert team.evolve() == 1
        rows = store.query("SELECT * FROM experiments WHERE origin = 'llm_evolve'")
        assert len(rows) == 1
        assert rows[0]["family"] == "llm_evolve:transfer"
        assert rows[0]["fields"] == ["ocf"]
        assert "ocf_b" not in rows[0]["expr"]
        assert store.kv_get("agent_evolve:last")["enqueued"] == 1
        assert "You annotate WorldQuant" not in _blob(backend.calls[0])
    finally:
        store.close()


def test_critic_outage_approves_at_neutral_score(tmp_path):
    backend = RoleBackend(
        {
            "researcher": [
                json.dumps(
                    {"hypotheses": [_idea("drift", SIGN, units=["ratio"], settings={"decay": 3, "neutralization": "SECTOR"})]}
                )
            ],
            "critic": ["not json"],
        }
    )
    store, _pipeline, team = _team(tmp_path, backend)
    try:
        assert team.research_dataset(DATASET) == 1
        rows = store.query("SELECT * FROM experiments WHERE origin = 'llm'")
        assert len(rows) == 1
        assert rows[0]["priority"] == 65
        assert rows[0]["fields"] == ["ebit"]
        assert rows[0]["family"] == "llm:drift"
        assert rows[0]["settings"]["decay"] == 3
        stats = store.kv_get("agent_stats")
        assert stats["critic"]["failures"] == 1
        assert stats["researcher"]["failures"] == 0
        assert stats["researcher"]["enqueued"] == 1
    finally:
        store.close()


def test_backend_errors_return_empty(tmp_path):
    hypothesis = [_idea("drift", SIGN, units=["ratio"])]
    for name, reply in (("down", RuntimeError("down")), ("garbage", "%%%"), ("empty", "")):
        backend = StaticBackend(reply)
        store, pipeline, team = _team(tmp_path / name, backend)
        try:
            row = _finish(store, pipeline.base_settings(), expr=NEAR, sharpe=1.5, checks=_fail_checks(1.5))
            assert team.wants_rescue(row) is True
            assert team.research_dataset(DATASET) == 0
            assert team.evolve() == 0
            assert team.rescue(row) == 0
            assert team.wants_rescue(row) is True
            assert team.update_memo() == ""
            reviewed = team.critique(hypothesis, {})
            assert reviewed[0]["score"] == 5
            assert reviewed[0]["verdict"] == "approve"
            assert reviewed[0]["reasons"] == "critic unavailable"
            assert store.query("SELECT id FROM experiments WHERE origin = 'llm'") == []
            assert store.kv_get("agent_evolve:last") is None
            assert store.kv_get(f"rescued:{row['id']}") is None
            stats = store.kv_get("agent_stats")
            for role in ("researcher", "evolution", "rescue", "memo", "critic"):
                assert stats[role]["failures"] >= 1
                assert stats[role]["enqueued"] == 0
        finally:
            store.close()


def test_json_schema_falls_back_when_unsupported(tmp_path):
    inner = RoleBackend(
        {
            "researcher": [json.dumps({"hypotheses": [_idea("drift", SIGN, units=["ratio"], settings={"decay": 2})]})],
            "critic": [
                json.dumps(
                    {"reviews": [{"name": "drift", "score": 8, "verdict": "approve", "reasons": "ok", "risks": []}]}
                )
            ],
        }
    )
    proxy = Proxy(Narrow(inner))
    store, _pipeline, team = _team(tmp_path, proxy)
    try:
        assert team.research_dataset(DATASET) == 1
        assert [sorted(set(item) - {"json_mode"}) for item in proxy.attempts] == [
            ["json_schema"],
            [],
            ["effort", "json_schema"],
            ["json_schema"],
            [],
        ]
        assert len(inner.calls) == 2
        row = store.query("SELECT * FROM experiments WHERE origin = 'llm'")[0]
        assert row["priority"] == 80
        assert row["fields"] == ["ebit"]
    finally:
        store.close()


def test_critique_score_threshold(tmp_path):
    backend = RoleBackend(
        {
            "critic": [
                json.dumps(
                    {
                        "reviews": [
                            {"name": "edge", "score": 5, "verdict": "reject", "reasons": "borderline", "risks": ["turnover"]},
                            {"name": "nope", "score": 4, "verdict": "approve", "reasons": "crowded", "risks": ["prod"]},
                            {"name": "keep", "score": 8, "verdict": "approve", "reasons": "fresh", "risks": ["coverage"]},
                        ]
                    }
                )
            ]
        }
    )
    store, _pipeline, team = _team(tmp_path, backend)
    try:
        result = team.critique(
            [
                {"name": "edge", "template": "ts_rank(X, 20)", "rationale": "a"},
                {"name": "nope", "template": "ts_zscore(X, 20)", "rationale": "b"},
                {"name": "keep", "template": "ts_mean(X, 20)", "rationale": "c"},
            ],
            {"submitted_themes": ["SUBMITTED_THEME_QQ"]},
        )
        by_name = {item["name"]: item for item in result}
        assert by_name["edge"]["verdict"] == "approve" and by_name["edge"]["score"] == 5
        assert by_name["nope"]["verdict"] == "reject" and by_name["nope"]["score"] == 4
        assert by_name["keep"]["verdict"] == "approve" and by_name["keep"]["score"] == 8
        assert by_name["keep"]["risks"] == ["coverage"]
        assert "SUBMITTED_THEME_QQ" in _blob(backend.calls[0])
        assert "ROLE: CRITIC" in _blob(backend.calls[0])
        assert "IS Sharpe >= 1.58" in _blob(backend.calls[0])
    finally:
        store.close()


def test_lazy_researcher_disabled_backend_and_run_role(tmp_path):
    backend = RoleBackend(
        {
            "researcher": [json.dumps({"hypotheses": [_idea("drift", SIGN, units=["ratio"])]})],
            "critic": [
                json.dumps(
                    {"reviews": [{"name": "drift", "score": 7, "verdict": "approve", "reasons": "ok", "risks": []}]}
                )
            ],
        }
    )
    store, _pipeline, team = _team(tmp_path / "lazy", backend, with_researcher=False)
    try:
        assert team.researcher is None
        assert team.research_dataset(DATASET) == 1
        assert isinstance(team.researcher, LLMResearcher)
        assert (tmp_path / "lazy" / "agent_cache" / "annotations" / f"{DATASET}.json").is_file()
        row = store.query("SELECT * FROM experiments WHERE origin = 'llm'")[0]
        assert row["priority"] == 75
        assert "You annotate WorldQuant" not in "".join(_blob(call) for call in backend.calls)
    finally:
        store.close()

    disabled = RoleBackend({}, configured=False)
    store, pipeline, team = _team(tmp_path / "off", disabled)
    try:
        assert team.enabled is False
        assert team.memo_text() == ""
        assert team.research_dataset(DATASET) == 0
        assert team.evolve() == 0
        assert team.rescue({"status": "done", "id": 1, "sharpe": 2.0}) == 0
        assert team.update_memo() == ""
        assert disabled.calls == []
        with pytest.raises(AssertionError, match="keep"):
            team.run_role("critic", lambda: (_ for _ in ()).throw(AssertionError("keep")))

        def _fail():
            raise RuntimeError("x")

        assert team.run_role("researcher", _fail) == 0
        assert team.run_role("researcher", lambda: 3) == 3
        stats = store.kv_get("agent_stats")["researcher"]
        assert stats["calls"] == 2
        assert stats["failures"] == 1
        assert stats["enqueued"] == 3
        store.kv_set("submitted_alphas", [f"T{i}-" + ("y" * 400) for i in range(25)])
        themes = team.submitted_themes()
        assert len(themes) == 20
        assert themes[0].startswith("T0-")
        assert all(len(item) <= 240 for item in themes)
        row = _finish(store, pipeline.base_settings(), expr=NEAR, sharpe=1.5, checks=_fail_checks(1.5))
        store.kv_set("crowded:USA:crowded_alpha_field", True)
        errors = []

        def work():
            try:
                team.leaderboard(5)
                team.near_misses(5)
                team.crowded_summary()
                team.submitted_themes()
                team.memo_text()
                team.wants_rescue(row)
                assert team.enabled is False
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=work) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
    finally:
        store.close()
