from generation_two.core.sa_weighting_policy import (
    equal_weight,
    inverse_risk_weight,
    inverse_volatility_placeholder,
    quality_weight,
)


def test_equal_weight_sums_to_one():
    weights = equal_weight([{}, {}, {}])

    assert len(weights) == 3
    assert round(sum(weights), 10) == 1.0


def test_quality_weight_handles_missing_or_zero_quality():
    weights = quality_weight([{"quality_score": 0}, {"quality_score": None}, {}])

    assert weights == equal_weight([{}, {}, {}])
    assert round(sum(weights), 10) == 1.0


def test_quality_weight_uses_positive_quality_scores():
    weights = quality_weight([{"quality_score": 2}, {"quality_score": 1}])

    assert weights[0] > weights[1]
    assert round(sum(weights), 10) == 1.0


def test_inverse_risk_weight_handles_zero_and_missing_risk():
    weights = inverse_risk_weight([{"risk_score": 0}, {"risk_score": 1}, {"risk_score": None}])

    assert weights[0] > weights[1]
    assert weights[2] == 0
    assert round(sum(weights), 10) == 1.0


def test_inverse_risk_weight_fallback_for_invalid_values():
    weights = inverse_risk_weight([{"risk_score": None}, {"risk_score": -1}])

    assert weights == equal_weight([{}, {}])


def test_inverse_volatility_placeholder_does_not_fake_volatility():
    placeholder = inverse_volatility_placeholder([{}, {}])

    assert placeholder["available"] is False
    assert placeholder["weights"] == [None, None]
    assert "generate_stats(alpha)" in placeholder["note"]
