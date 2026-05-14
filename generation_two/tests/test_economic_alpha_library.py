from generation_two.core.economic_alpha_library import (
    ECONOMIC_ALPHA_FAMILIES,
    classify_fields,
    get_allowed_lookbacks,
    get_family_for_field,
    get_preferred_operators,
    is_heavy_operator,
    is_lookback_allowed,
    is_operator_compatible,
)


EXPECTED_FAMILIES = {
    "analyst_revision_momentum",
    "earnings_surprise_momentum",
    "quality_profitability",
    "value_reversal",
    "low_volatility_stability",
    "sentiment_innovation_score",
    "short_term_reversal",
    "medium_term_momentum",
}


def test_all_economic_alpha_families_exist():
    assert set(ECONOMIC_ALPHA_FAMILIES) == EXPECTED_FAMILIES
    for family in ECONOMIC_ALPHA_FAMILIES.values():
        assert family.name
        assert family.hypothesis
        assert family.field_keywords
        assert family.preferred_operators
        assert family.allowed_lookbacks
        assert family.default_direction in {"positive", "negative"}
        assert family.avoid_rules
        assert family.heavy_operator_policy


def test_smart_ests_classified_as_analyst_revision_momentum():
    assert get_family_for_field("smart_ests") == "analyst_revision_momentum"
    assert get_family_for_field({"id": "consensus_forecast"}) == "analyst_revision_momentum"


def test_pred_surps_classified_as_earnings_surprise_momentum():
    assert get_family_for_field("pred_surps") == "earnings_surprise_momentum"
    assert get_family_for_field("earnings_surprise_score") == "earnings_surprise_momentum"


def test_innovation_score_classified_as_sentiment_innovation_score():
    assert get_family_for_field("innovation_score") == "sentiment_innovation_score"


def test_qes_sinc_classified_as_sentiment_innovation_score():
    assert get_family_for_field("qes_sinc") == "sentiment_innovation_score"


def test_bvps_classified_as_value_reversal():
    assert get_family_for_field("bvps") == "value_reversal"
    assert get_family_for_field("book_value_yield") == "value_reversal"


def test_roe_and_margin_classified_as_quality_profitability():
    assert get_family_for_field("roe") == "quality_profitability"
    assert get_family_for_field("gross_margin") == "quality_profitability"


def test_unknown_fields_do_not_crash():
    assert get_family_for_field("unmapped_field_xyz") is None
    assert get_family_for_field(None) is None
    assert classify_fields(["unmapped_field_xyz", None]) == {}
    assert get_preferred_operators("missing_family") == []
    assert get_allowed_lookbacks("missing_family") == []
    assert is_lookback_allowed("missing_family", 20) is False
    assert is_lookback_allowed("quality_profitability", "bad") is False


def test_classify_fields_does_not_invent_fields():
    fields = ["smart_ests", "pred_surps", "innovation_score", "unknown_field"]

    classified = classify_fields(fields)
    emitted = [field for family_fields in classified.values() for field in family_fields]

    assert set(emitted) <= set(fields)
    assert "unknown_field" not in emitted
    assert classified["analyst_revision_momentum"] == ["smart_ests"]
    assert classified["earnings_surprise_momentum"] == ["pred_surps"]
    assert classified["sentiment_innovation_score"] == ["innovation_score"]


def test_operator_compatibility_works():
    assert is_operator_compatible("analyst_revision_momentum", "ts_delta") is True
    assert is_operator_compatible("quality_profitability", "ts_rank") is True
    assert is_operator_compatible("quality_profitability", "ts_corr") is False
    assert is_operator_compatible("quality_profitability", "unknown_operator") is False
    assert is_operator_compatible("missing_family", "ts_rank") is False


def test_heavy_operators_are_detected():
    assert is_heavy_operator("ts_corr") is True
    assert is_heavy_operator("ts_covariance") is True
    assert is_heavy_operator("ts_regression") is True
    assert is_heavy_operator("ts_rank") is False
    assert is_heavy_operator(None) is False


def test_allowed_lookbacks_are_safe_defaults():
    assert is_lookback_allowed("short_term_reversal", 10) is True
    assert is_lookback_allowed("short_term_reversal", 60) is False
    assert get_allowed_lookbacks(None) == []
