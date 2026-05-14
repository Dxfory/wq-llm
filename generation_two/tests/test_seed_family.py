from generation_two.core.seed_family import (
    bucket_lookback,
    compute_structure_family_key,
    deduplicate_seed_records,
    extract_fields,
    extract_lookbacks,
    extract_operators,
    infer_field_family,
    make_seed_record,
    parse_expression,
    quality_score,
)


def test_parse_operators_fields_and_lookbacks():
    expression = "rank(ts_zscore(ts_corr(anl10_cpsfq1_smart_ests_v1_2357, mdl140_qes_sinc_neut, 20), 10))"

    assert extract_operators(expression) == ["rank", "ts_zscore", "ts_corr"]
    assert extract_fields(expression) == ["anl10_cpsfq1_smart_ests_v1_2357", "mdl140_qes_sinc_neut"]
    assert extract_lookbacks(expression) == [20, 10]

    parsed = parse_expression(expression)
    assert parsed["first_ts_operator"] == "ts_zscore"
    assert parsed["template_family"] == "pairwise_relationship"
    assert parsed["field_families"] == ["analyst quarterly forecast", "model/qes score"]


def test_field_family_classifier_matches_step_1_1_families():
    expected = {
        "anl10_cpsfq1_smart_ests": "analyst quarterly forecast",
        "anl10_cpsfy1_forecast": "analyst yearly forecast",
        "anl10_bpsfq1_consensus": "analyst quarterly balance-sheet forecast",
        "anl10_bpsfy1_consensus_4306": "analyst yearly balance-sheet forecast",
        "anl10_bpsff_4316": "analyst balance-sheet forecast",
        "anl10_cpsnormal_decrease_fq1": "analyst normal forecast",
        "anl10_cpsinnovation_score": "innovation score",
        "anl14_actual_value_cfps_fy0": "actual/value/fundamental actual",
        "annual_basic_eps_value_fast_d1": "annual fundamental",
        "mdl140_qes_sinc_neut": "model/qes score",
        "qes_alpha_score": "model/qes score",
        "sinc_alpha_score": "model/qes score",
        "credit_risk_coverage_score_main": "risk/credit score",
        "portfolio_risk_score": "risk/credit score",
        "debt_leverage_liquidity_current_ratio": "financial strength",
        "eps_pred_surps_surprise": "earnings surprise",
        "sales_revenue_growth": "growth",
        "roe_roa_ebit_ebitda_cashflow_profit_margin": "quality/profitability",
        "bvps_book_value_valuation_yield": "value/valuation",
        "close_open_high_low_volume_vwap_return": "price/volume",
        "unmapped_field": "unknown",
    }

    for field, family in expected.items():
        assert infer_field_family(field) == family


def test_bucket_lookbacks_preserves_common_values_and_buckets_gaps():
    assert bucket_lookback(5) == "LB_5"
    assert bucket_lookback(20) == "LB_20"
    assert bucket_lookback(7) == "LB_5_9"
    assert bucket_lookback(45) == "LB_30_59"
    assert bucket_lookback(300) == "LB_252_PLUS"


def test_structure_family_key_replaces_fields_and_buckets_lookbacks():
    key = compute_structure_family_key("ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20)")

    assert key == "ts_rank(ANALYST_QUARTERLY_FORECAST_FIELD,LB_20)"

    zscore_key = compute_structure_family_key("ts_zscore(anl14_actual_value_cfps_fy0, 20)")
    assert zscore_key == "ts_zscore(ACTUAL_VALUE_FIELD,LB_20)"

    bucketed_key = compute_structure_family_key("ts_delta(sales_revenue_growth, 45)")
    assert bucketed_key == "ts_delta(GROWTH_FIELD,LB_30_59)"


def test_same_structure_family_key_for_related_analyst_fields():
    first = compute_structure_family_key("ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20)")
    second = compute_structure_family_key("ts_rank(anl10_cpsfq2_consensus_2377, 20)")

    assert first == second


def test_quality_score_is_explainable_and_penalizes_missing_expression():
    good = quality_score({"sharpe": 0.5, "fitness": 0.6, "returns": 0.2, "drawdown": 0.1, "expression": "ts_rank(x, 20)"})
    missing = quality_score({"sharpe": 0.5, "fitness": 0.6, "returns": 0.2, "drawdown": 0.1, "expression": ""})

    assert good > 0.5
    assert missing < good


def test_deduplicate_same_family_keeps_best_seed():
    rows = [
        {"id": 1, "alpha_id": "weak", "expression": "ts_rank(anl10_cpsfq1_smart_ests, 20)", "sharpe": 0.45},
        {"id": 2, "alpha_id": "best", "expression": "ts_rank(anl10_cpsfq2_consensus, 20)", "sharpe": 0.9},
        {"id": 3, "alpha_id": "other", "expression": "ts_delta(anl14_actual_value, 10)", "sharpe": 0.6},
    ]
    seeds = [make_seed_record(row) for row in rows]

    kept, families, duplicates = deduplicate_seed_records(seeds)

    assert duplicates == 1
    assert len(kept) == 2
    assert kept[0]["alpha_id"] == "best"
    analyst_family = [record for record in families if "ANALYST_QUARTERLY_FORECAST_FIELD" in record["structure_family_key"]][0]
    assert analyst_family["count"] == 2
    assert analyst_family["kept_seed_id"] == "best"
