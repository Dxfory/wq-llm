import subprocess
import sys
from pathlib import Path

from generation_two.core.alpha_hashing import (
    build_family_key,
    candidate_hash,
    canonical_settings,
    expression_hash,
    family_hash,
    hash_candidate,
    hash_expression,
    hash_family,
    hash_settings,
    normalize_expression,
    settings_hash,
)


def _settings(**overrides):
    base = {
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "neutralization": "SUBINDUSTRY",
        "decay": 4,
        "truncation": 0.08,
        "pasteurization": "ON",
        "nanHandling": "OFF",
        "unitHandling": "VERIFY",
        "language": "FASTEXPR",
        "instrumentType": "EQUITY",
    }
    base.update(overrides)
    return base


def test_normalize_expression_canonicalizes_case_whitespace_and_numbers():
    raw = " Rank( ts_zscore( anl10_cpsnormal_increase_fy1 , 50.0 ) ) "
    assert normalize_expression(raw) == "rank(ts_zscore(anl10_cpsnormal_increase_fy1,50))"


def test_same_expression_same_settings_have_same_candidate_hash_even_if_queue_id_changes():
    expr_a = expression_hash(normalize_expression("Rank( field_a , 20.0 )"))
    expr_b = expression_hash(normalize_expression(" rank(field_a,20) "))
    assert expr_a == expr_b

    settings_a = settings_hash({**_settings(), "queue_id": "queue_1"})
    settings_b = settings_hash({**_settings(), "queue_id": "queue_2"})
    assert settings_a == settings_b
    assert candidate_hash(expr_a, settings_a) == candidate_hash(expr_b, settings_b)


def test_same_expression_different_settings_not_deduped_incorrectly():
    expr = expression_hash(normalize_expression("rank(ts_zscore(field_a,20))"))
    fast = settings_hash(_settings(decay=0))
    slow = settings_hash(_settings(decay=8))
    assert fast != slow
    assert candidate_hash(expr, fast) != candidate_hash(expr, slow)


def test_family_hash_groups_structurally_similar_fields_in_same_family():
    settings = _settings()
    first = family_hash(
        "rank(ts_zscore(anl10_cpsnormal_increase_fy1,50))",
        settings,
        field_family=["analyst_normal_forecast"],
    )
    second = family_hash(
        "Rank( ts_zscore( anl10_cpsnormal_decrease_fy1 , 50.0 ) )",
        settings,
        field_family=["analyst_normal_forecast"],
    )
    assert first == second


def test_family_hash_changes_when_lookback_bucket_changes():
    settings = _settings()
    short = family_hash("rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))", settings)
    long = family_hash("rank(ts_zscore(anl10_cpsnormal_increase_fy1,120))", settings)
    assert short != long


def test_different_operator_structure_changes_family_hash():
    settings = _settings()
    ranked_zscore = family_hash("rank(ts_zscore(anl10_cpsnormal_increase_fy1,50))", settings)
    ranked_mean = family_hash("rank(ts_mean(anl10_cpsnormal_increase_fy1,50))", settings)
    assert ranked_zscore != ranked_mean


def test_missing_settings_use_deterministic_defaults():
    assert canonical_settings({}) == canonical_settings(None)
    assert settings_hash({}) == settings_hash(None)
    assert settings_hash({"queue_id": "ignored"}) == settings_hash({})


def test_lookbacks_bucket_consistently_within_bucket():
    settings = _settings()
    a = family_hash("rank(ts_zscore(anl10_cpsnormal_increase_fy1,41))", settings)
    b = family_hash("rank(ts_zscore(anl10_cpsnormal_increase_fy1,60))", settings)
    c = family_hash("rank(ts_zscore(anl10_cpsnormal_increase_fy1,61))", settings)
    assert a == b
    assert a != c


def test_candidate_hash_stable_across_python_runs():
    module_path = str(Path("generation_two/core/alpha_hashing.py").resolve())
    code = (
        "import importlib.util; "
        f"spec=importlib.util.spec_from_file_location('alpha_hashing_stability',{module_path!r}); "
        "mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "expr=mod.expression_hash(mod.normalize_expression('Rank(ts_zscore(field_a,20.0))')); "
        "settings=mod.settings_hash({'region':'USA','universe':'TOP3000','delay':1,"
        "'neutralization':'SUBINDUSTRY','decay':4,'truncation':0.08,"
        "'pasteurization':'ON','nanHandling':'OFF','unitHandling':'VERIFY',"
        "'language':'FASTEXPR','instrumentType':'EQUITY'}); "
        "print(mod.candidate_hash(expr, settings))"
    )
    first = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    second = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert first == second
    assert first.startswith("candh_")


def test_v2_plan_aliases_match_existing_function_names():
    expr = normalize_expression("rank(ts_zscore(field_a,20))")
    settings = _settings()
    family_key = build_family_key(expr, settings)
    assert hash_expression(expr) == expression_hash(expr)
    assert hash_settings(settings) == settings_hash(settings)
    assert hash_candidate(expression_hash(expr), settings_hash(settings)) == candidate_hash(
        expression_hash(expr),
        settings_hash(settings),
    )
    assert hash_family(family_key) == family_hash(expr, settings)
