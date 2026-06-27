"""Template and settings expansion for Alpha Factory discovery."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable


N_VALUES = [10, 20, 30, 40, 50, 60, 70, 90, 120]
M_VALUES = [3, 5, 7, 10, 15, 20]
D_VALUES = [1, 3, 5, 10]
DECAY_VALUES = [1, 3, 5, 8, 10, 15]
TRUNCATION_VALUES = [0.03, 0.05, 0.08]


@dataclass(frozen=True)
class ExpressionTemplate:
    family: str
    template: str
    parameter_names: tuple[str, ...]
    intent: str


TEMPLATES = [
    ExpressionTemplate("ts_zscore", "ts_zscore({field}, {N})", ("N",), "high_alpha"),
    ExpressionTemplate("rank_ts_zscore", "rank(ts_zscore({field}, {N}))", ("N",), "high_alpha"),
    ExpressionTemplate("ts_rank", "ts_rank({field}, {N})", ("N",), "high_alpha"),
    ExpressionTemplate("rank_ts_rank", "rank(ts_rank({field}, {N}))", ("N",), "high_alpha"),
    ExpressionTemplate("ts_mean_ts_zscore", "ts_mean(ts_zscore({field}, {N}), {M})", ("N", "M"), "turnover_reduction"),
    ExpressionTemplate("rank_ts_mean_ts_zscore", "rank(ts_mean(ts_zscore({field}, {N}), {M}))", ("N", "M"), "turnover_reduction"),
    ExpressionTemplate("ts_mean_rank_ts_zscore", "ts_mean(rank(ts_zscore({field}, {N})), {M})", ("N", "M"), "turnover_reduction"),
    ExpressionTemplate("ts_mean_ts_rank", "ts_mean(ts_rank({field}, {N}), {M})", ("N", "M"), "turnover_reduction"),
    ExpressionTemplate("rank_ts_mean_ts_rank", "rank(ts_mean(ts_rank({field}, {N}), {M}))", ("N", "M"), "turnover_reduction"),
    ExpressionTemplate("ts_delta_ts_zscore", "ts_delta(ts_zscore({field}, {N}), {D})", ("N", "D"), "high_alpha"),
    ExpressionTemplate("rank_ts_delta_ts_zscore", "rank(ts_delta(ts_zscore({field}, {N}), {D}))", ("N", "D"), "high_alpha"),
    ExpressionTemplate("ts_min_ts_zscore", "ts_min(ts_zscore({field}, {N}), {M})", ("N", "M"), "high_alpha"),
    ExpressionTemplate("ts_max_ts_zscore", "ts_max(ts_zscore({field}, {N}), {M})", ("N", "M"), "high_alpha"),
]


def iter_expression_specs(field: str) -> Iterable[dict[str, object]]:
    for template in TEMPLATES:
        for params in _parameter_grid(template.parameter_names):
            expression = template.template.format(field=field, **params)
            yield {
                "expression": expression,
                "expression_family": template.family,
                "parameter_signature": _parameter_signature(params),
                "parameters": params,
                "template_intent": template.intent,
            }


def iter_settings() -> Iterable[dict[str, object]]:
    for decay, truncation in product(DECAY_VALUES, TRUNCATION_VALUES):
        yield {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "language": "Fast Expression",
            "neutralization": "Sector",
            "pasteurization": "On",
            "decay": decay,
            "truncation": truncation,
        }


def _parameter_grid(names: tuple[str, ...]) -> Iterable[dict[str, int]]:
    values_by_name = {"N": N_VALUES, "M": M_VALUES, "D": D_VALUES}
    for values in product(*(values_by_name[name] for name in names)):
        yield dict(zip(names, values))


def _parameter_signature(parameters: dict[str, int]) -> str:
    return ";".join(f"{name}={parameters[name]}" for name in sorted(parameters))
