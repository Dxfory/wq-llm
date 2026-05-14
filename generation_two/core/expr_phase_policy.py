"""Shared expression phase policy for generic template operator selection."""

import logging
import os
from collections import Counter
from typing import Dict, Iterable, List, Tuple

logger = logging.getLogger(__name__)

PHASE_A_TS_WHITELIST = {
    "ts_rank",
    "ts_mean",
    "ts_delta",
    "ts_std_dev",
    "ts_zscore",
}

GENERIC_ARITHMETIC_BLOCKLIST = {
    "add",
    "subtract",
    "multiply",
    "divide",
    "signed_power",
}


def get_expr_phase() -> str:
    """Return the configured expression phase, defaulting to Phase A."""
    phase = os.getenv("WQ_EXPR_PHASE", "").strip().upper()
    if phase in {"A", "B", "C"}:
        return phase

    if _env_bool("WQ_ENABLE_PHASE_C"):
        return "C"
    if _env_bool("WQ_ENABLE_PHASE_B"):
        return "B"

    return "A"


def is_phase_b_enabled() -> bool:
    """Return True only for the controlled Phase B builder gate."""
    phase = os.getenv("WQ_EXPR_PHASE", "").strip().upper()
    return phase == "B" or _env_bool("WQ_ENABLE_PHASE_B")


def is_phase_c_enabled() -> bool:
    """Return True only for the controlled Phase C builder gate."""
    phase = os.getenv("WQ_EXPR_PHASE", "").strip().upper()
    return phase == "C" or _env_bool("WQ_ENABLE_PHASE_C")


def filter_operator_pool(
    operators: Iterable[Dict],
    *,
    min_size: int = 1,
    context: str = "generic",
) -> Tuple[List[Dict], Dict[str, int]]:
    """Filter operators according to the configured expression phase.

    Phase A is intentionally narrow for generic placeholder/operator-selection
    paths. Phase B and Phase C keep that same generic fallback policy;
    controlled builders are the only path that may emit wider families.
    """
    operators = list(operators or [])
    phase = get_expr_phase()
    blocked_counts = Counter()

    effective_phase = "A" if phase in {"B", "C"} else phase

    if effective_phase != "A":
        logger.debug(
            "Expression phase policy: phase=%s effective_phase=%s context=%s filtered_operator_pool=%d/%d blocked=%s",
            phase,
            effective_phase,
            context,
            len(operators),
            len(operators),
            dict(blocked_counts),
        )
        return operators, dict(blocked_counts)

    filtered = []
    for op in operators:
        name = operator_name(op).lower()
        blocked_family = phase_a_block_reason(name)
        if blocked_family:
            blocked_counts[blocked_family] += 1
            continue
        filtered.append(op)

    logger.debug(
        "Expression phase policy: phase=%s effective_phase=%s context=%s filtered_operator_pool=%d/%d blocked=%s",
        phase,
        effective_phase,
        context,
        len(filtered),
        len(operators),
        dict(blocked_counts),
    )

    if len(filtered) < min_size:
        logger.warning(
            "Expression phase policy removed too many operators: phase=%s context=%s filtered=%d required=%d",
            phase,
            context,
            len(filtered),
            min_size,
        )
        return [], dict(blocked_counts)

    return filtered, dict(blocked_counts)


def phase_a_block_reason(name: str) -> str:
    """Return the Phase A block family for an operator name, or empty string."""
    name = (name or "").strip().lower()
    if not name:
        return "empty"
    if name.startswith("group_"):
        return "group"
    if name.startswith("reduce_"):
        return "reduce"
    if name.startswith("vec_"):
        return "vec"
    if name in {"trade_when", "bucket"}:
        return "special"
    if name in GENERIC_ARITHMETIC_BLOCKLIST:
        return "generic_arithmetic"
    if name.startswith("ts_") and name not in PHASE_A_TS_WHITELIST:
        return "ts"
    return ""


def operator_name(op: Dict) -> str:
    """Return a canonical operator name from common operator dict shapes."""
    if not isinstance(op, dict):
        return str(op or "").strip()
    return str(op.get("name") or op.get("id") or "").strip()


def _env_bool(name: str) -> bool:
    value = os.getenv(name, "").strip().lower()
    return value in {"1", "true", "yes", "y", "on"}
