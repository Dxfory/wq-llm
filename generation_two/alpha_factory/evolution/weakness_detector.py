"""Detect factor weaknesses for targeted sidecar evolution plans."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from generation_two.alpha_factory.common import CONFIG_DIR, get_metric, parse_simple_yaml


def detect_weaknesses(record: dict[str, Any], config_dir: Path = CONFIG_DIR) -> list[str]:
    thresholds = parse_simple_yaml(config_dir / "thresholds.yaml").get("validated_pool", {})
    if not isinstance(thresholds, dict):
        thresholds = {}
    weaknesses: list[str] = []
    category = str(record.get("category") or "")
    if category == "timeout_final" or record.get("do_not_retry_now") is True:
        weaknesses.append("timeout_final")
    sharpe = get_metric(record, "sharpe")
    if sharpe is not None and sharpe < 0:
        weaknesses.append("negative_sharpe")
    turnover = get_metric(record, "turnover")
    if turnover is not None and turnover > float(thresholds.get("high_turnover", 0.7)):
        weaknesses.append("high_turnover")
    fitness = get_metric(record, "fitness")
    if fitness is not None and fitness < float(thresholds.get("weak_fitness", 0.4)) and (sharpe is None or sharpe >= 0):
        weaknesses.append("weak_fitness")
    return sorted(set(weaknesses))
