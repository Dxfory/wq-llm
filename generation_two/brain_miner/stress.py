"""Stress ranking for alphas that already passed submission checks.

The live stress test showed four submittable alphas that were one signal with
different decay and blend weights. This module groups those copies and ranks
the group by the margins that actually failed under stress: sub-universe,
production correlation, turnover, and the weakest calendar year when known.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_BLEND_WEIGHT = re.compile(r"\+\s*\d+(?:\.\d+)?\s*\*\s*rank\(")
_LOWER_IS_BETTER = frozenset({"SELF_CORRELATION", "PROD_CORRELATION", "HIGH_TURNOVER"})


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            number = float(raw)
        except ValueError:
            return None
    else:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _year(value: object) -> int | None:
    number = _as_float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def normalize_submission_expr(expr: str) -> str:
    """Collapse blend weights so `+ 0.5 * rank(` and `+ 1 * rank(` share a family."""
    return _BLEND_WEIGHT.sub("+ W * rank(", expr or "")


def submission_family(row: Mapping[str, Any]) -> tuple:
    settings = row.get("settings") if isinstance(row.get("settings"), Mapping) else {}
    fields = tuple(sorted(str(item) for item in (row.get("fields") or []) if isinstance(item, str)))
    delay = row.get("delay")
    if delay is None:
        delay = settings.get("delay")
    return (
        normalize_submission_expr(str(row.get("expr") or "")),
        str(settings.get("neutralization") or ""),
        str(settings.get("region") or row.get("region") or ""),
        str(settings.get("universe") or row.get("universe") or ""),
        "" if delay is None else str(delay),
        fields,
    )


def check_margin(checks: object, name: str) -> float | None:
    if not isinstance(checks, Sequence) or isinstance(checks, (str, bytes)):
        return None
    for check in checks:
        if not isinstance(check, Mapping) or check.get("name") != name:
            continue
        value = _as_float(check.get("value"))
        limit = _as_float(check.get("limit"))
        if value is None or limit is None:
            return None
        if name in _LOWER_IS_BETTER:
            return limit - value
        return value - limit
    return None


def yearly_summary(rows: object) -> dict[str, Any]:
    parsed: list[dict[str, Any]] = []
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            year = _year(row.get("year"))
            sharpe = _as_float(row.get("sharpe"))
            if year is None or sharpe is None:
                continue
            parsed.append(
                {
                    "year": year,
                    "sharpe": sharpe,
                    "returns": _as_float(row.get("returns")),
                    "drawdown": _as_float(row.get("drawdown")),
                    "turnover": _as_float(row.get("turnover")),
                    "fitness": _as_float(row.get("fitness")),
                }
            )
    if not parsed:
        return {}
    worst = min(parsed, key=lambda item: (item["sharpe"], item["year"]))
    by_year = {item["year"]: item["sharpe"] for item in parsed}
    negative = [item["year"] for item in parsed if item["sharpe"] < 0]
    return {
        "worst_year": worst["year"],
        "worst_year_sharpe": worst["sharpe"],
        "sharpe_2020": by_year.get(2020),
        "sharpe_2022": by_year.get(2022),
        "sharpe_2023": by_year.get(2023),
        "negative_years": negative,
        "positive_year_share": sum(item["sharpe"] > 0 for item in parsed) / len(parsed),
        "year_min": min(by_year),
        "year_max": max(by_year),
    }


def _headroom(row: Mapping[str, Any], check_name: str, column: str, limit: float) -> float | None:
    margin = check_margin(row.get("submit_checks"), check_name)
    if margin is not None:
        return margin
    value = _as_float(row.get(column))
    if value is None:
        return None
    return limit - value


def stress_score(row: Mapping[str, Any]) -> float:
    """Higher is safer to submit. Sub-universe margin dominates a razor-thin pass."""
    sub_margin = check_margin(row.get("submit_checks"), "LOW_SUB_UNIVERSE_SHARPE")
    prod = _headroom(row, "PROD_CORRELATION", "prod_corr", 0.7)
    self_corr = _headroom(row, "SELF_CORRELATION", "self_corr", 0.7)
    fitness = _as_float(row.get("fitness")) or 0.0
    sharpe = _as_float(row.get("sharpe")) or 0.0
    turnover = _as_float(row.get("turnover")) or 0.0
    returns = _as_float(row.get("returns"))
    drawdown = _as_float(row.get("drawdown"))
    ratio = (returns / drawdown) if returns is not None and drawdown else 0.0
    score = 4.0 * (sub_margin or 0.0)
    score += 2.0 * (prod or 0.0)
    score += 0.5 * (self_corr or 0.0)
    score += max(0.0, fitness - 1.0)
    score += 0.25 * max(0.0, sharpe - 1.58)
    score -= 2.0 * turnover
    score += 0.1 * ratio
    stress = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    nested = stress.get("stress") if isinstance(stress, Mapping) else None
    worst = _as_float(nested.get("worst_year_sharpe")) if isinstance(nested, Mapping) else None
    if worst is not None:
        score += 0.5 * worst
        if worst < 0:
            score -= 2.0
    return round(score, 4)


def _reasons(row: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    sub_margin = check_margin(row.get("submit_checks"), "LOW_SUB_UNIVERSE_SHARPE")
    if sub_margin is not None:
        if sub_margin <= 0:
            reasons.append("sub-universe margin is zero")
        else:
            reasons.append(f"sub-universe margin {sub_margin:.2f}")
    prod = _headroom(row, "PROD_CORRELATION", "prod_corr", 0.7)
    if prod is not None:
        reasons.append(f"production-correlation headroom {prod:.2f}")
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    stress = meta.get("stress") if isinstance(meta, Mapping) else None
    if isinstance(stress, Mapping) and _as_float(stress.get("worst_year_sharpe")) is not None:
        reasons.append(
            f"weakest year {stress.get('worst_year')} sharpe {float(stress['worst_year_sharpe']):.2f}"
        )
    return reasons


def submission_picks(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[Mapping[str, Any]]] = {}
    for row in rows:
        if not row.get("submittable"):
            continue
        groups.setdefault(submission_family(row), []).append(row)
    picks: list[dict[str, Any]] = []
    for members in groups.values():
        ranked = sorted(members, key=lambda item: (-stress_score(item), int(item.get("id") or 0)))
        best = ranked[0]
        settings = best.get("settings") if isinstance(best.get("settings"), Mapping) else {}
        picks.append(
            {
                "id": best.get("id"),
                "alpha_id": best.get("alpha_id"),
                "score": stress_score(best),
                "sharpe": best.get("sharpe"),
                "fitness": best.get("fitness"),
                "turnover": best.get("turnover"),
                "sub_sharpe": best.get("sub_sharpe"),
                "self_corr": best.get("self_corr"),
                "prod_corr": best.get("prod_corr"),
                "neutralization": settings.get("neutralization"),
                "decay": settings.get("decay"),
                "family_size": len(members),
                "also": [item.get("alpha_id") for item in ranked[1:] if item.get("alpha_id")],
                "reasons": _reasons(best),
                "expr": best.get("expr"),
            }
        )
    picks.sort(key=lambda item: (-float(item["score"]), int(item.get("id") or 0)))
    return picks
