from generation_two.core.field_family_classifier import (
    CANONICAL_FAMILIES,
    audit_field_families,
    classify_field_family,
    classify_many_fields,
    primary_field_family,
)


def test_supported_canonical_family_labels():
    assert CANONICAL_FAMILIES == (
        "analyst_quarterly_forecast",
        "analyst_yearly_forecast",
        "analyst_balance_sheet_forecast",
        "analyst_normal_forecast",
        "earnings_surprise",
        "quality_profitability",
        "value_valuation",
        "growth",
        "financial_strength",
        "risk_credit_score",
        "innovation_score",
        "annual_fundamental",
        "actual_value_fundamental",
        "price_volume",
        "model_qes_score",
        "esg_policy",
        "environmental_social",
        "unknown",
    )


def test_required_worldquant_field_examples():
    examples = {
        "anl10_cpsfq1_smart_ests_v1_2357": "analyst_quarterly_forecast",
        "anl10_cpsfy2_smart_ests_v2_2359": "analyst_yearly_forecast",
        "anl10_cpsfq1_pred_surps_v2_2364": "earnings_surprise",
        "anl10_bpsff_4316": "analyst_balance_sheet_forecast",
        "anl10_cpsnormal_increase_fy1": "analyst_normal_forecast",
        "anl10_cpsff_2371": "analyst_normal_forecast",
        "anl11_1g": "analyst_normal_forecast",
        "anl11_1pme": "analyst_normal_forecast",
        "anl11_1tic": "analyst_normal_forecast",
        "mdl140_qes_sinc_comp": "model_qes_score",
        "mdl219_1_actrtn36m": "model_qes_score",
        "fnd44_cashflow_accruals": "annual_fundamental",
        "annual_basic_eps_value_fast_d1": "annual_fundamental",
        "anl14_actual_value_cfps_fy0": "actual_value_fundamental",
        "anti_pollution_policy_industry_percentile": "esg_policy",
        "credit_risk_growth_score_main": "risk_credit_score",
        "credit_risk_coverage_score_main": "risk_credit_score",
    }

    for field_name, expected_family in examples.items():
        assert classify_field_family(field_name) == expected_family


def test_price_volume_fields():
    assert classify_field_family("close") == "price_volume"
    assert classify_field_family("volume") == "price_volume"
    assert classify_field_family("vwap") == "price_volume"
    assert classify_field_family("adjusted_price") == "price_volume"


def test_broad_field_family_patterns():
    assert classify_field_family("roe_ebitda_margin") == "quality_profitability"
    assert classify_field_family("bvps_book_value_yield") == "value_valuation"
    assert classify_field_family("sales_growth") == "growth"
    assert classify_field_family("operating_leverage") == "financial_strength"
    assert classify_field_family("cpsinnovation_score") == "innovation_score"
    assert classify_field_family("environmental_social_governance_score") == "environmental_social"


def test_audit_discovered_innovation_analyst_fields():
    examples = [
        "anl10_cpsinnovate_decrease_fy1",
        "anl10_cpsinnovate_decrease_fy2",
        "anl10_cpsinnovate_increase_fq1",
        "anl10_cpsinnovate_increase_fy1",
        "cpsinnovate_custom_signal",
        "innovate_revision_score",
    ]

    for field_name in examples:
        assert classify_field_family(field_name) == "innovation_score"


def test_audit_discovered_generic_annual_fundamental_fields():
    examples = [
        "annual_accounts_receivable_total",
        "annual_accounts_receivable_total_fast_d1",
        "annual_additional_paid_in_capital",
        "annual_avg_diluted_shares_count",
        "annual_cash_change_amount_fast_d1",
        "annual_gross_capex_total_fast_d1",
        "annual_current_unearned_revenue_total",
    ]

    for field_name in examples:
        assert classify_field_family(field_name) == "annual_fundamental"


def test_audit_discovered_annual_financial_strength_fields():
    examples = [
        "annual_current_liabilities_total",
        "annual_accrued_liabilities_change_fast_d1",
        "annual_debt_total",
        "annual_leverage_ratio",
        "annual_solvency_score",
    ]

    for field_name in examples:
        assert classify_field_family(field_name) == "financial_strength"


def test_audit_discovered_annual_profitability_quality_fields():
    examples = [
        "annual_earnings_before_tax_total",
        "annual_earnings_before_tax_total_fast_d1",
        "annual_ebit_total",
        "annual_ebitda_total",
        "annual_profit_margin",
        "annual_cashflow_total",
        "annual_accrual_ratio",
    ]

    for field_name in examples:
        assert classify_field_family(field_name) == "quality_profitability"


def test_unknown_field_fallback():
    assert classify_field_family("totally_other_field") == "unknown"
    assert classify_field_family("") == "unknown"
    assert classify_field_family(None) == "unknown"


def test_rule_ordering_specific_patterns_win_before_broad_keywords():
    assert classify_field_family("credit_risk_growth_score_main") == "risk_credit_score"
    assert classify_field_family("anti_pollution_policy_industry_percentile") == "esg_policy"
    assert classify_field_family("anl10_cpsfq1_pred_surps_v2_2364") == "earnings_surprise"
    assert classify_field_family("anl14_actual_value_cfps_fy0") == "actual_value_fundamental"
    assert classify_field_family("fnd44_cashflow_accruals") == "annual_fundamental"
    assert classify_field_family("mdl219_1_actrtn36m") == "model_qes_score"


def test_classify_many_fields_preserves_input_order():
    fields = ["close", "anl10_cpsfy2_smart_ests_v2_2359", "unknown_x"]

    assert classify_many_fields(fields) == [
        "price_volume",
        "analyst_yearly_forecast",
        "unknown",
    ]


def test_primary_field_family_ignores_unknown_and_uses_frequency():
    fields = ["unknown_x", "close", "volume", "sales_growth"]

    assert primary_field_family(fields) == "price_volume"


def test_primary_field_family_tie_breaks_by_canonical_order():
    fields = ["sales_growth", "close", "revenue_growth", "volume"]

    assert primary_field_family(fields) == "growth"


def test_primary_field_family_unknown_when_no_known_fields():
    assert primary_field_family([]) == "unknown"
    assert primary_field_family(["unmapped_a", "unmapped_b"]) == "unknown"


def test_audit_field_families_reports_unknown_ratio_and_distribution():
    fields = [
        "anl10_cpsfq1_smart_ests_v1_2357",
        "close",
        "volume",
        "unmapped_a",
        "unmapped_b",
    ]

    audit = audit_field_families(fields)

    assert audit["total_fields"] == 5
    assert audit["known_count"] == 3
    assert audit["unknown_count"] == 2
    assert audit["unknown_ratio"] == 0.4
    assert audit["family_distribution"] == {
        "analyst_quarterly_forecast": 1,
        "price_volume": 2,
        "unknown": 2,
    }
    assert audit["unknown_examples"] == ["unmapped_a", "unmapped_b"]
    assert any("Unknown ratio is high" in action for action in audit["recommended_actions"])


def test_audit_empty_fields_is_safe():
    audit = audit_field_families([])

    assert audit["total_fields"] == 0
    assert audit["known_count"] == 0
    assert audit["unknown_count"] == 0
    assert audit["unknown_ratio"] == 0.0
    assert audit["family_distribution"] == {}
    assert audit["recommended_actions"]
