import json
from pathlib import Path

import pytest

from generation_two.brain_miner.config import MinerConfig
from generation_two.brain_miner.fastexpr import (
    Call,
    Number,
    negate,
    operator_count,
    parse,
    substitute,
    to_source,
    walk,
)
from generation_two.brain_miner.hypothesis_library import (
    DEFAULT_LIBRARY_DIR,
    enqueue_library,
    field_types,
    library_candidates,
    library_path,
    load_library,
)
from generation_two.brain_miner.pipeline import Pipeline
from generation_two.brain_miner.store import ExperimentStore
from generation_two.brain_miner.typesys import ExpressionValidator

POSITIVE = "ts_rank(winsorize(ts_backfill(X, 120), std=4), 66)"
NEGATIVE = "ts_zscore(winsorize(ts_backfill(X, 120), std=4), 22)"
CATALOG = (
    Path(__file__).resolve().parents[1]
    / "brain_miner"
    / "data"
    / "catalog"
    / "USA_1_TOP3000"
    / "fields"
)
ORIGINAL_DATASETS = {
    "sustainable_profit",
    "expected_move",
    "board_network",
    "insider_feats",
    "quant_factor_lib",
    "finnews_nlp_scores",
}
_LOOKBACK_OPS = {
    "ts_rank",
    "ts_zscore",
    "ts_delta",
    "ts_av_diff",
    "ts_backfill",
    "ts_mean",
    "ts_std_dev",
}
_VECTOR_REDUCERS = ("vec_avg(X)", "vec_sum(X)", "vec_count(X)", "vec_stddev(X)")


def _annotation(**overrides):
    row = {
        "concept": "test metric",
        "unit": "ratio",
        "update_frequency": "daily",
        "signal_candidate": True,
        "direction": "positive",
    }
    row.update(overrides)
    return row


def _library(**overrides):
    payload = {
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "generated_by": "test",
        "datasets": {
            "demo": {
                "summary": "Synthetic dataset for loader tests.",
                "field_types": {
                    "alpha_metric": "MATRIX",
                    "beta_metric": "MATRIX",
                    "gamma_metric": "MATRIX",
                },
                "annotations": {
                    "alpha_metric": _annotation(),
                    "beta_metric": _annotation(direction="negative"),
                    "gamma_metric": _annotation(direction="unknown"),
                },
                "hypotheses": [
                    {
                        "name": "Positive drift",
                        "rationale": "A rising reading is good news.",
                        "template": POSITIVE,
                        "fields": ["alpha_metric", "beta_metric", "gamma_metric"],
                        "expected_sign": "positive",
                        "settings": {"decay": 4, "neutralization": "INDUSTRY", "truncation": 0.05},
                    },
                    {
                        "name": "Negative shock",
                        "rationale": "A high reading predicts weaker returns.",
                        "template": NEGATIVE,
                        "fields": ["alpha_metric", "beta_metric", "gamma_metric"],
                        "expected_sign": "negative",
                        "settings": {"decay": 8, "neutralization": "SECTOR", "truncation": 0.08},
                    },
                ],
            }
        },
    }
    payload.update(overrides)
    return payload


def _write(tmp_path, payload):
    path = tmp_path / "library.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_library_path_uses_region_delay_universe():
    path = library_path("USA", 1, "TOP3000")
    assert path == DEFAULT_LIBRARY_DIR / "USA_1_TOP3000.json"
    assert path.name == "USA_1_TOP3000.json"


def test_load_library_rejects_schema_errors(tmp_path):
    missing = _library()
    del missing["datasets"]
    with pytest.raises(ValueError, match="missing key: datasets"):
        load_library(_write(tmp_path, missing))

    bad_enum = _library()
    bad_enum["datasets"]["demo"]["annotations"]["alpha_metric"]["unit"] = "dollars"
    with pytest.raises(ValueError, match="bad enum"):
        load_library(_write(tmp_path, bad_enum))

    bad_sign = _library()
    bad_sign["datasets"]["demo"]["hypotheses"][0]["expected_sign"] = "up"
    with pytest.raises(ValueError, match="bad enum"):
        load_library(_write(tmp_path, bad_sign))

    bad_neut = _library()
    bad_neut["datasets"]["demo"]["hypotheses"][0]["settings"]["neutralization"] = "CROWDING"
    with pytest.raises(ValueError, match="bad enum"):
        load_library(_write(tmp_path, bad_neut))

    no_slot = _library()
    no_slot["datasets"]["demo"]["hypotheses"][0]["template"] = "ts_rank(close, 66)"
    with pytest.raises(ValueError, match="template without slot X"):
        load_library(_write(tmp_path, no_slot))

    unknown_field = _library()
    unknown_field["datasets"]["demo"]["hypotheses"][0]["fields"] = [
        "alpha_metric",
        "beta_metric",
        "not_a_field",
    ]
    with pytest.raises(ValueError, match="not listed in field_types"):
        load_library(_write(tmp_path, unknown_field))

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_library(broken)


def test_candidates_expand_negate_and_keep_settings(tmp_path):
    library = load_library(_write(tmp_path, _library()))
    candidates = library_candidates(library, "demo", priority=45.0)
    assert len(candidates) == 6
    positive = [row for row in candidates if row.family == "library:positive_drift"]
    negative = [row for row in candidates if row.family == "library:negative_shock"]
    assert [row.fields for row in positive] == [
        ("alpha_metric",),
        ("beta_metric",),
        ("gamma_metric",),
    ]
    assert [row.fields for row in negative] == [
        ("alpha_metric",),
        ("beta_metric",),
        ("gamma_metric",),
    ]
    for row in positive:
        assert row.stage == 1
        assert row.origin == "library"
        assert row.priority == 45.0
        assert row.settings_overrides == {
            "decay": 4,
            "neutralization": "INDUSTRY",
            "truncation": 0.05,
        }
        assert row.expr == to_source(substitute(POSITIVE, {"X": row.fields[0]}))
    for row in negative:
        raw = to_source(substitute(NEGATIVE, {"X": row.fields[0]}))
        assert row.expr == negate(raw)
        assert row.expr.startswith("-")
        assert row.settings_overrides == {
            "decay": 8,
            "neutralization": "SECTOR",
            "truncation": 0.08,
        }
    custom = library_candidates(library, "demo", priority=17.5)
    assert {row.priority for row in custom} == {17.5}
    copied = field_types(library, "demo")
    copied["alpha_metric"] = "VECTOR"
    assert field_types(library, "demo")["alpha_metric"] == "MATRIX"
    with pytest.raises(ValueError, match="unknown dataset"):
        library_candidates(library, "missing")


def test_enqueue_library_dedupes(tmp_path):
    library = load_library(_write(tmp_path, _library()))
    config = MinerConfig(data_dir=tmp_path)
    store = ExperimentStore(config.db_path)
    try:
        pipeline = Pipeline(store, config)
        first = enqueue_library(pipeline, library)
        assert first == {"demo": 6}
        assert store.kv_get("library_enqueued:demo") == 6
        pending = store.fetch_pending(20)
        assert len(pending) == 6
        assert {row["origin"] for row in pending} == {"library"}
        assert {row["dataset_id"] for row in pending} == {"demo"}
        assert {row["priority"] for row in pending} == {45.0}
        by_expr = {row["expr"]: row for row in pending}
        positive_expr = to_source(substitute(POSITIVE, {"X": "alpha_metric"}))
        assert by_expr[positive_expr]["settings"]["decay"] == 4
        assert by_expr[positive_expr]["settings"]["neutralization"] == "INDUSTRY"
        assert by_expr[positive_expr]["settings"]["truncation"] == 0.05
        assert by_expr[positive_expr]["settings"]["region"] == "USA"
        second = enqueue_library(pipeline, library)
        assert second == {"demo": 0}
        assert store.kv_get("library_enqueued:demo") == 0
        assert store.counts_by_status().get("pending") == 6
    finally:
        store.close()


def test_shipped_usa_library_candidates_validate():
    library = load_library(library_path("USA", 1, "TOP3000"))
    assert library["region"] == "USA"
    assert library["universe"] == "TOP3000"
    assert library["delay"] == 1
    assert library["generated_by"] == "offline analyst"
    assert ORIGINAL_DATASETS <= set(library["datasets"])
    assert 7 <= len(library["datasets"]) - len(ORIGINAL_DATASETS) <= 9
    total = 0
    for dataset_id, block in library["datasets"].items():
        cached = json.loads((CATALOG / f"{dataset_id}.json").read_text(encoding="utf-8"))
        known = {item["id"]: item["type"] for item in cached["items"]}
        coverage = {item["id"]: item.get("coverage") or 0 for item in cached["items"]}
        assert 4 <= len(block["hypotheses"]) <= 6
        for field_id, kind in block["field_types"].items():
            assert known[field_id] == kind
        if dataset_id not in ORIGINAL_DATASETS:
            assert any(
                "group_rank(ts_rank(winsorize(ts_backfill(" in hypothesis["template"]
                and 'densify(bucket(group_rank(cap, sector), range="0,1,0.1"))' in hypothesis["template"]
                for hypothesis in block["hypotheses"]
            )
            for hypothesis in block["hypotheses"]:
                assert 3 <= len(hypothesis["fields"]) <= 15
                op_count = operator_count(parse(hypothesis["template"]))
                assert 3 <= op_count <= 8, (dataset_id, hypothesis["name"], op_count)
                settings = hypothesis["settings"]
                assert settings["neutralization"] in {"INDUSTRY", "SUBINDUSTRY"}
                assert 4 <= settings["decay"] <= 10
                assert 0.05 <= float(settings["truncation"]) <= 0.08
                vector_fields = [
                    field_id
                    for field_id in hypothesis["fields"]
                    if block["field_types"][field_id] == "VECTOR"
                ]
                if vector_fields:
                    assert any(reducer in hypothesis["template"] for reducer in _VECTOR_REDUCERS)
                for field_id in hypothesis["fields"]:
                    assert coverage[field_id] >= 0.4, (dataset_id, field_id, coverage[field_id])
                for node in walk(parse(hypothesis["template"])):
                    if isinstance(node, Call) and node.name in _LOOKBACK_OPS and len(node.args) >= 2:
                        if isinstance(node.args[1], Number):
                            assert 20 <= node.args[1].value <= 252, (
                                dataset_id,
                                hypothesis["name"],
                                node.name,
                                node.args[1].value,
                            )
        validator = ExpressionValidator(field_types(library, dataset_id), max_operators=12)
        candidates = library_candidates(library, dataset_id)
        assert candidates
        for candidate in candidates:
            result = validator.validate(candidate.expr)
            assert result.ok, (dataset_id, candidate.expr, result.errors)
            assert result.operator_count <= 12
            assert candidate.stage == 1
            assert candidate.origin == "library"
            assert candidate.fields[0] in block["field_types"]
        total += len(candidates)
    assert total > 0
