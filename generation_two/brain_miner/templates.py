"""Staged FASTEXPR templates for systematic alpha search.

Stage 1 probes every usable field with a few robust transforms, expands the
fields that show signal across operators and windows, stage 2 wraps survivors in
group-relative operators, and stage 3 targets the specific failing checks
(turnover, sub-universe, fitness) with gating, smoothing and settings changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

BACKFILL_DAYS = 120


def preprocess(field_id: str, field_type: str = "MATRIX", reducer: str = "vec_avg") -> str:
    source = f"{reducer}({field_id})" if field_type == "VECTOR" else field_id
    return f"winsorize(ts_backfill({source}, {BACKFILL_DAYS}), std=4)"


@dataclass(frozen=True)
class Candidate:
    expr: str
    stage: int
    origin: str
    family: str
    priority: float = 0.0
    fields: tuple[str, ...] = ()
    settings_overrides: Mapping[str, Any] = field(default_factory=dict)
    meta: Mapping[str, Any] = field(default_factory=dict)


PROBES: tuple[tuple[str, str], ...] = (
    ("rank", "rank({b})"),
    ("ts_rank_66", "ts_rank({b}, 66)"),
    ("ts_zscore_22", "ts_zscore({b}, 22)"),
    ("ts_delta_120", "ts_delta({b}, 120)"),
)

EXPANSION_OPS: tuple[str, ...] = (
    "ts_rank",
    "ts_zscore",
    "ts_scale",
    "ts_delta",
    "ts_av_diff",
    "ts_mean",
    "ts_arg_min",
    "ts_arg_max",
    "ts_quantile",
    "ts_std_dev",
)
EXPANSION_WINDOWS: tuple[int, ...] = (22, 66, 120, 240)

SIZE_BUCKET = "densify(bucket(group_rank(cap, sector), range=\"0,1,0.1\"))"
GROUPS: tuple[tuple[str, str], ...] = (
    ("sector", "sector"),
    ("industry", "industry"),
    ("subindustry", "subindustry"),
    ("size_in_sector", SIZE_BUCKET),
)
GROUP_OPS: tuple[str, ...] = ("group_rank", "group_zscore", "group_neutralize")

TRADE_WHEN_EVENTS: tuple[tuple[str, str], ...] = (
    ("volume_spike", "volume > adv20"),
    ("volume_peak_5", "ts_arg_max(volume, 5) < 1"),
    ("big_move", "ts_rank(abs(returns), 60) > 0.9"),
    ("vol_regime", "ts_std_dev(returns, 20) > ts_std_dev(returns, 120)"),
)


def probe_candidates(field_id: str, field_type: str = "MATRIX", *, dataset_id: str | None = None) -> list[Candidate]:
    base = preprocess(field_id, field_type)
    out = [
        Candidate(expr=template.format(b=base), stage=1, origin="probe", family=f"probe:{name}", fields=(field_id,))
        for name, template in PROBES
    ]
    if field_type == "VECTOR":
        out.append(
            Candidate(
                expr=f"rank({preprocess(field_id, field_type, 'vec_sum')})",
                stage=1,
                origin="probe",
                family="probe:rank_vec_sum",
                fields=(field_id,),
            )
        )
    return out


def expansion_candidates(
    field_id: str, field_type: str = "MATRIX", *, sign: int = 1, priority: float = 0.0
) -> list[Candidate]:
    base = preprocess(field_id, field_type)
    out = []
    for op in EXPANSION_OPS:
        for window in EXPANSION_WINDOWS:
            body = f"{op}({base}, {window})"
            expr = f"-{body}" if sign < 0 else body
            out.append(Candidate(expr=expr, stage=1, origin="expand", family=f"expand:{op}", priority=priority, fields=(field_id,)))
    return out


def _unwrap_rank(expr: str) -> str | None:
    """Return the magnitude-preserving inner signal of rank(B) / -rank(B), or None."""
    for prefix, sign in (("rank(", ""), ("-rank(", "-")):
        if expr.startswith(prefix) and expr.endswith(")"):
            inner = expr[len(prefix) : -1]
            depth = 0
            for ch in inner:
                depth += {"(": 1, ")": -1}.get(ch, 0)
                if depth < 0:
                    return None
            if depth == 0:
                return f"{sign}{inner}" if sign else inner
    return None


def group_candidates(expr: str, *, fields: Sequence[str] = (), priority: float = 0.0) -> list[Candidate]:
    out = []
    for op in GROUP_OPS:
        for group_name, group_expr in GROUPS:
            out.append(
                Candidate(
                    expr=f"{op}({expr}, {group_expr})",
                    stage=2,
                    origin="group",
                    family=f"group:{op}:{group_name}",
                    priority=priority,
                    fields=tuple(fields),
                )
            )
    inner = _unwrap_rank(expr)
    if inner is not None:
        for op in ("group_zscore", "group_neutralize"):
            for group_name, group_expr in GROUPS:
                out.append(
                    Candidate(
                        expr=f"{op}({inner}, {group_expr})",
                        stage=2,
                        origin="group",
                        family=f"group:{op}_raw:{group_name}",
                        priority=priority,
                        fields=tuple(fields),
                    )
                )
    return out


def refine_candidates(
    expr: str,
    fail_names: Iterable[str],
    *,
    turnover: float | None,
    settings: Mapping[str, Any],
    fields: Sequence[str] = (),
    priority: float = 0.0,
) -> list[Candidate]:
    """Targeted stage-3 variants for a strong alpha that still fails some IS checks."""
    fails = set(fail_names)
    decay = int(settings.get("decay") or 0)
    neutralization = str(settings.get("neutralization") or "SUBINDUSTRY")
    out: list[Candidate] = []

    def add(new_expr: str, family: str, **overrides: Any) -> None:
        out.append(
            Candidate(
                expr=new_expr,
                stage=3,
                origin="refine",
                family=family,
                priority=priority,
                fields=tuple(fields),
                settings_overrides=overrides,
            )
        )

    tvr = turnover or 0.0
    if "LOW_FITNESS" in fails and tvr <= 0.3:
        add(f"signed_power(rank({expr}) - 0.5, 2)", "refine:tail_weight2")
        add(f"signed_power(rank({expr}) - 0.5, 3)", "refine:tail_weight3")
    high_turnover = tvr > 0.3 or "HIGH_TURNOVER" in fails or ("LOW_FITNESS" in fails and tvr > 0.16)
    if high_turnover:
        for new_decay in sorted({decay + 4, decay + 8, 15} - {decay}):
            add(expr, f"refine:decay{new_decay}", decay=new_decay)
        add(f"ts_decay_linear({expr}, 10)", "refine:ts_decay_linear")
        add(f"ts_mean({expr}, 5)", "refine:ts_mean5")
        for name, event in TRADE_WHEN_EVENTS:
            add(f"trade_when({event}, {expr}, -1)", f"refine:trade_when:{name}")
    if fails & {"LOW_SUB_UNIVERSE_SHARPE", "CONCENTRATED_WEIGHT", "LOW_ROBUST_UNIVERSE_SHARPE"}:
        add(f"group_rank({expr}, {SIZE_BUCKET})", "refine:size_bucket")
        for neut in ("INDUSTRY", "SECTOR", "MARKET"):
            if neut != neutralization:
                add(expr, f"refine:neut:{neut.lower()}", neutralization=neut)
        add(expr, "refine:trunc0.05", truncation=0.05)
    if fails & {"LOW_SHARPE", "LOW_2Y_SHARPE", "IS_LADDER_SHARPE"} and not high_turnover:
        for neut in ("INDUSTRY", "SECTOR", "STATISTICAL"):
            if neut != neutralization:
                add(expr, f"refine:neut:{neut.lower()}", neutralization=neut)
        for new_decay in sorted({max(0, decay - 4), decay + 4} - {decay}):
            add(expr, f"refine:decay{new_decay}", decay=new_decay)
    if "LOW_TURNOVER" in fails:
        add(expr, "refine:decay0", decay=0)
    seen: set[tuple[str, tuple[tuple[str, Any], ...]]] = set()
    unique = []
    for cand in out:
        key = (cand.expr, tuple(sorted(cand.settings_overrides.items())))
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique


def combo_candidates(
    primary: str,
    secondary: str,
    *,
    fields: Sequence[str] = (),
    priority: float = 0.0,
    weights: Sequence[str] = ("0.5", "1"),
) -> list[Candidate]:
    """Balanced blends: two crowded but different signals decorrelate from any single production alpha."""
    return [
        Candidate(
            expr=f"rank({primary}) + {w} * rank({secondary})",
            stage=4,
            origin="combo",
            family=f"combo:w{w}",
            priority=priority,
            fields=tuple(fields),
        )
        for w in weights
    ]
