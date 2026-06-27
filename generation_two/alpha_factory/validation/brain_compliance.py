"""Manual-review Brain compliance checks for Alpha Factory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from generation_two.alpha_factory.common import CONFIG_DIR, get_metric, parse_simple_yaml
from generation_two.alpha_factory.validation.expression_validator import validate_expression


def load_submit_thresholds(config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    thresholds = parse_simple_yaml(config_dir / "thresholds.yaml")
    submit = thresholds.get("submit_shortlist")
    return submit if isinstance(submit, dict) else {}


def compliance_report(record: dict[str, Any], config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    rules = parse_simple_yaml(config_dir / "brain_submit_rules.yaml")
    thresholds = load_submit_thresholds(config_dir)
    expression = str(record.get("expression") or "")
    validation = validate_expression(expression, config_dir=config_dir)
    reasons = list(validation.reasons)

    checks = {
        "auto_submit_allowed": False,
        "manual_review_only": True,
        "worldquant_api_allowed": False,
        "submit_alpha_allowed": False,
        "expression_valid": validation.is_valid,
    }
    if rules.get("auto_submit_allowed") is not False:
        reasons.append("config_auto_submit_must_be_false")

    for metric_name, threshold_key, comparison in [
        ("sharpe", "min_sharpe", "min"),
        ("fitness", "min_fitness", "min"),
        ("returns", "min_returns", "min"),
        ("turnover", "max_turnover", "max"),
        ("drawdown", "max_drawdown", "max"),
    ]:
        value = get_metric(record, metric_name)
        threshold = thresholds.get(threshold_key)
        if threshold is None:
            continue
        if value is None:
            reasons.append(f"missing_{metric_name}")
            continue
        if comparison == "min" and value < float(threshold):
            reasons.append(f"{metric_name}_below_{threshold_key}")
        if comparison == "max" and value > float(threshold):
            reasons.append(f"{metric_name}_above_{threshold_key}")

    return {
        "checks": checks,
        "thresholds": thresholds,
        "submit_shortlist_eligible": validation.is_valid and not reasons,
        "reasons": sorted(set(reasons)),
        "note": "Manual review only; Alpha Factory never submits alphas.",
    }
