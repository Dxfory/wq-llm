"""Score validated factor candidates for research value and risk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from generation_two.alpha_factory.common import CONFIG_DIR, get_metric, parse_simple_yaml


def score_factor(record: dict[str, Any], config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    thresholds = parse_simple_yaml(config_dir / "thresholds.yaml").get("validated_pool", {})
    if not isinstance(thresholds, dict):
        thresholds = {}
    sharpe = get_metric(record, "sharpe") or 0.0
    fitness = get_metric(record, "fitness") or 0.0
    returns = get_metric(record, "returns") or 0.0
    turnover = get_metric(record, "turnover")
    drawdown = get_metric(record, "drawdown")

    quality = 50.0
    quality += max(min(sharpe, 2.5), -2.5) * 18.0
    quality += max(min(fitness, 1.5), -1.5) * 16.0
    quality += max(min(returns, 0.3), -0.3) * 60.0
    if drawdown is not None:
        quality -= max(drawdown - 0.1, 0.0) * 35.0
    quality = round(max(0.0, min(100.0, quality)), 2)

    risk = 20.0
    if turnover is not None and turnover > float(thresholds.get("high_turnover", 0.7)):
        risk += min((turnover - float(thresholds.get("high_turnover", 0.7))) * 35.0, 45.0)
    if drawdown is not None and drawdown > 0.15:
        risk += min((drawdown - 0.15) * 80.0, 25.0)
    if any(marker in str(record.get("expression") or "").lower() for marker in ("mdl", "qes", "sinc", "model", "score")):
        risk += 15.0
    risk = round(max(0.0, min(100.0, risk)), 2)

    tags: list[str] = []
    if sharpe >= float(thresholds.get("strong_sharpe", 1.0)):
        tags.append("strong_seed")
    elif sharpe >= float(thresholds.get("min_promising_sharpe", 0.4)):
        tags.append("promising")
    if turnover is not None and turnover > float(thresholds.get("high_turnover", 0.7)):
        tags.append("high_turnover")
    if fitness < float(thresholds.get("weak_fitness", 0.4)):
        tags.append("weak_fitness")
    if sharpe < 0:
        tags.append("negative_sharpe")

    return {
        "quality_score": quality,
        "risk_score": risk,
        "quality_tags": sorted(set(tags)),
    }
