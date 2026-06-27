"""Sidecar Template Lab candidate generation.

P3 is feature-flag-ready but not integrated into Step4. This module is pure,
offline, and sidecar-only: no API calls, no credentials, no DB writes, no GUI,
and no Submit Alpha automation.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from .alpha_hashing import candidate_hash, expression_hash, family_hash, normalize_expression, settings_hash
except ImportError:  # pragma: no cover - supports direct CLI path imports
    from alpha_hashing import candidate_hash, expression_hash, family_hash, normalize_expression, settings_hash


SCHEMA_VERSION = "2.0"

DEFAULT_FIELDS = {
    "analyst_normal_forecast": ["anl10_cpsnormal_increase_fy1"],
    "analyst_quarterly_forecast": ["anl10_cpsfq1_smart_ests_v1_2357", "anl10_cpsfq1_pred_surps_v2_2364"],
    "analyst_yearly_forecast": ["anl10_cpsfy2_smart_ests_v2_2359"],
    "quality_profitability": ["fnd44_cashflow_accruals"],
    "actual_value_fundamental": ["anl14_actvalue_cfps_fy0"],
    "model_qes_score": ["mdl140_qes_sinc_comp", "mdl140_qes_sinc_neut"],
    "price_volume": ["returns", "volume", "adv20", "close"],
    "unknown": ["returns"],
}

LOOKBACK_VALUES = [5, 10, 20, 40, 60, 120]
SHORT_LOOKBACK_VALUES = [3, 5, 10, 20]
LONG_LOOKBACK_VALUES = [40, 60, 120, 252]
NEUTRALIZATIONS = ["MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY"]
DECAYS = [0, 2, 4, 5, 8, 10]
TRUNCATIONS = [0.01, 0.03, 0.05, 0.08, 0.10]


@dataclass(frozen=True)
class TemplateSeed:
    template_id: str
    template_expression: str
    economic_theme: str
    economic_rationale: str
    field_family: str
    operator_family: list[str]
    default_lookbacks: list[int]
    parameter_slots: dict[str, list[Any]]
    preferred_region: str
    preferred_universe: str
    preferred_delay: int
    preferred_neutralization: str
    preferred_decay: int
    preferred_truncation: float
    status: str
    base_weight: float
    generation_role: str


@dataclass(frozen=True)
class TemplateLabConfig:
    max_candidates: int = 500
    seed: int = 42
    exploit_share: float = 0.60
    mutation_share: float = 0.25
    exploration_share: float = 0.15
    include_cooldown: bool = False
    include_retired: bool = False
    created_at_utc: str | None = None


@dataclass(frozen=True)
class TemplateLabCandidate:
    candidate_id: str
    template_id: str
    template_signature: str
    expression: str
    economic_theme: str
    economic_rationale: str
    generation_mode: str
    field_family: str
    operator_family: list[str]
    lookback_values: list[int]
    region: str
    universe: str
    delay: int
    neutralization: str
    decay: int
    truncation: float
    source_template_score: float | None
    source_template_status: str | None
    source_confidence_score: float | None
    dedup_key: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "candidate_id": self.candidate_id,
            "template_id": self.template_id,
            "template_signature": self.template_signature,
            "expression": self.expression,
            "economic_theme": self.economic_theme,
            "economic_rationale": self.economic_rationale,
            "generation_mode": self.generation_mode,
            "field_family": self.field_family,
            "operator_family": list(self.operator_family),
            "lookback_values": list(self.lookback_values),
            "region": self.region,
            "universe": self.universe,
            "delay": self.delay,
            "neutralization": self.neutralization,
            "decay": self.decay,
            "truncation": self.truncation,
            "source_template_score": self.source_template_score,
            "source_template_status": self.source_template_status,
            "source_confidence_score": self.source_confidence_score,
            "dedup_key": self.dedup_key,
            "created_at_utc": self.created_at_utc,
            "submit_alpha_allowed": False,
            "auto_submit_allowed": False,
        }


def load_seed_templates(path: str | Path) -> list[TemplateSeed]:
    seeds: list[TemplateSeed] = []
    for row in _read_jsonl(Path(path)):
        seed = _coerce_seed(row)
        if seed:
            seeds.append(seed)
    return seeds


def load_template_scorecard(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    rows = _read_jsonl(Path(path))
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        template_id = _text(row.get("template_id"))
        signature = _text(row.get("template_signature"))
        if template_id:
            index[template_id] = row
        if signature:
            index[signature] = row
    return index


def select_templates(
    seeds: Sequence[TemplateSeed],
    scorecard: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    generation_mode: str = "exploit",
    rng: random.Random | None = None,
    include_cooldown: bool = False,
    include_retired: bool = False,
) -> TemplateSeed:
    rng = rng or random.Random()
    eligible = _eligible_seeds(
        seeds,
        scorecard or {},
        generation_mode=generation_mode,
        include_cooldown=include_cooldown,
        include_retired=include_retired,
    )
    if not eligible:
        eligible = list(seeds)
    weights = [_selection_weight(seed, scorecard or {}, generation_mode) for seed in eligible]
    return rng.choices(eligible, weights=weights, k=1)[0]


def mutate_template(seed: TemplateSeed, rng: random.Random, *, generation_mode: str) -> dict[str, Any]:
    slots = seed.parameter_slots or {}
    lookback = _choose_int(slots.get("LOOKBACK"), seed.default_lookbacks, LOOKBACK_VALUES, rng)
    short = _choose_int(slots.get("SHORT_LOOKBACK"), [value for value in seed.default_lookbacks if value <= 20], SHORT_LOOKBACK_VALUES, rng)
    long = _choose_int(slots.get("LONG_LOOKBACK"), [value for value in seed.default_lookbacks if value >= 40], LONG_LOOKBACK_VALUES, rng)
    if short >= long:
        long = next((value for value in LONG_LOOKBACK_VALUES if value > short), max(short + 20, 40))
    settings = {
        "region": seed.preferred_region,
        "universe": seed.preferred_universe,
        "delay": seed.preferred_delay,
        "neutralization": seed.preferred_neutralization,
        "decay": seed.preferred_decay,
        "truncation": seed.preferred_truncation,
    }
    if generation_mode == "mutation":
        settings["neutralization"] = rng.choice(NEUTRALIZATIONS)
        settings["decay"] = rng.choice(DECAYS)
        settings["truncation"] = rng.choice(TRUNCATIONS)
        lookback = rng.choice(slots.get("LOOKBACK") or LOOKBACK_VALUES)
        short = rng.choice(slots.get("SHORT_LOOKBACK") or SHORT_LOOKBACK_VALUES)
        long = rng.choice([value for value in slots.get("LONG_LOOKBACK", LONG_LOOKBACK_VALUES) if int(value) > int(short)] or LONG_LOOKBACK_VALUES)
    elif generation_mode == "exploration":
        settings["neutralization"] = rng.choice(["MARKET", "SECTOR", "INDUSTRY"])
        settings["decay"] = rng.choice([0, 2, 4, 8])
    field = _choose_field(seed.field_family, rng)
    field_b = _choose_field(_secondary_family(seed.field_family), rng)
    return {
        "FIELD": field,
        "FIELD_A": field,
        "FIELD_B": field_b,
        "GROUP": settings["neutralization"],
        "LOOKBACK": int(lookback),
        "SHORT_LOOKBACK": int(short),
        "LONG_LOOKBACK": int(long),
        "settings": settings,
    }


def render_template_candidate(
    seed: TemplateSeed,
    mutation: Mapping[str, Any],
    *,
    generation_mode: str,
    scorecard: Mapping[str, Mapping[str, Any]] | None = None,
    created_at_utc: str | None = None,
    sequence: int = 0,
) -> TemplateLabCandidate | None:
    expression = seed.template_expression
    for placeholder in ("FIELD_A", "FIELD_B", "FIELD", "SHORT_LOOKBACK", "LONG_LOOKBACK", "LOOKBACK", "GROUP"):
        expression = expression.replace(placeholder, str(mutation.get(placeholder, placeholder)))
    if _has_unresolved_placeholder(expression):
        return None
    expression = _normalize_rendered_expression(expression)
    settings = dict(mutation.get("settings") or {})
    normalized = normalize_expression(expression)
    expr_hash = expression_hash(normalized)
    set_hash = settings_hash(settings)
    dedup_key = candidate_hash(expr_hash, set_hash)
    score = _scorecard_for_seed(seed, scorecard or {})
    template_signature = _template_signature(seed)
    created = created_at_utc or _utc_now()
    candidate_id = "tlab_" + _sha256_short(f"{seed.template_id}|{generation_mode}|{sequence}|{dedup_key}|{created}", 16)
    lookbacks = [int(value) for value in (mutation.get("SHORT_LOOKBACK"), mutation.get("LOOKBACK"), mutation.get("LONG_LOOKBACK")) if value is not None]
    return TemplateLabCandidate(
        candidate_id=candidate_id,
        template_id=seed.template_id,
        template_signature=template_signature,
        expression=expression,
        economic_theme=seed.economic_theme,
        economic_rationale=seed.economic_rationale,
        generation_mode=generation_mode,
        field_family=seed.field_family,
        operator_family=seed.operator_family,
        lookback_values=_unique_ints(lookbacks),
        region=str(settings.get("region", seed.preferred_region)),
        universe=str(settings.get("universe", seed.preferred_universe)),
        delay=int(settings.get("delay", seed.preferred_delay)),
        neutralization=str(settings.get("neutralization", seed.preferred_neutralization)),
        decay=int(settings.get("decay", seed.preferred_decay)),
        truncation=float(settings.get("truncation", seed.preferred_truncation)),
        source_template_score=_number(score.get("template_score")) if score else None,
        source_template_status=_text(score.get("template_status")) if score else None,
        source_confidence_score=_number(score.get("confidence_score")) if score else None,
        dedup_key=dedup_key,
        created_at_utc=created,
    )


def build_template_lab_candidates(
    seeds: Sequence[TemplateSeed],
    scorecard: Mapping[str, Mapping[str, Any]] | None = None,
    config: TemplateLabConfig | None = None,
) -> dict[str, Any]:
    config = config or TemplateLabConfig()
    rng = random.Random(config.seed)
    created_at = config.created_at_utc or _created_at_for_seed(config.seed)
    mode_plan = _mode_plan(config.max_candidates, config.exploit_share, config.mutation_share, config.exploration_share)
    candidates: list[dict[str, Any]] = []
    dedup_seen: set[str] = set()
    dedup_skipped = 0
    attempts = 0
    max_attempts = max(config.max_candidates * 20, 100)
    while len(candidates) < config.max_candidates and attempts < max_attempts:
        mode = mode_plan[len(candidates) % len(mode_plan)]
        attempts += 1
        seed = select_templates(
            seeds,
            scorecard or {},
            generation_mode=mode,
            rng=rng,
            include_cooldown=config.include_cooldown,
            include_retired=config.include_retired,
        )
        mutation = mutate_template(seed, rng, generation_mode=mode)
        candidate = render_template_candidate(
            seed,
            mutation,
            generation_mode=mode,
            scorecard=scorecard or {},
            created_at_utc=created_at,
            sequence=attempts,
        )
        if candidate is None:
            continue
        if candidate.dedup_key in dedup_seen:
            dedup_skipped += 1
            continue
        dedup_seen.add(candidate.dedup_key)
        candidates.append(candidate.to_dict())
    summary = summarize_template_lab(seeds, scorecard or {}, candidates, dedup_skipped)
    return {"candidates": candidates, "summary": summary}


def summarize_template_lab(
    seeds: Sequence[TemplateSeed],
    scorecard: Mapping[str, Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    dedup_skipped: int,
) -> dict[str, Any]:
    return {
        "total_seed_templates": len(seeds),
        "scorecard_templates_loaded": len({id(row) for row in scorecard.values()}),
        "candidates_generated": len(candidates),
        "generation_mode_distribution": dict(sorted(Counter(row.get("generation_mode") for row in candidates).items())),
        "economic_theme_distribution": dict(sorted(Counter(row.get("economic_theme") for row in candidates).items())),
        "top_source_templates": dict(Counter(row.get("template_id") for row in candidates).most_common(10)),
        "dedup_skipped_count": dedup_skipped,
        "submit_alpha_performed": False,
    }


def _eligible_seeds(
    seeds: Sequence[TemplateSeed],
    scorecard: Mapping[str, Mapping[str, Any]],
    *,
    generation_mode: str,
    include_cooldown: bool,
    include_retired: bool,
) -> list[TemplateSeed]:
    eligible: list[TemplateSeed] = []
    for seed in seeds:
        if seed.status == "retired" and not include_retired:
            continue
        if seed.status == "cooldown" and not include_cooldown:
            continue
        evidence = _scorecard_for_seed(seed, scorecard)
        evidence_status = _text(evidence.get("template_status")) if evidence else ""
        if evidence_status == "retired" and not include_retired:
            continue
        if evidence_status == "cooldown" and not include_cooldown:
            continue
        if generation_mode == "exploration" and seed.generation_role not in {"explore", "experimental", "balanced"}:
            continue
        eligible.append(seed)
    return eligible


def _selection_weight(seed: TemplateSeed, scorecard: Mapping[str, Mapping[str, Any]], generation_mode: str) -> float:
    weight = max(seed.base_weight, 0.01)
    evidence = _scorecard_for_seed(seed, scorecard)
    if evidence:
        status = _text(evidence.get("template_status"))
        score = _number(evidence.get("template_score"))
        confidence = _number(evidence.get("confidence_score")) or 0.0
        if status in {"active", "experimental"} and score is not None:
            weight *= 0.75 + (score / 100) * (0.75 + confidence)
        elif status == "insufficient_evidence":
            weight *= 1.0
    if generation_mode == "exploit" and seed.generation_role in {"exploit", "balanced"}:
        weight *= 1.25
    if generation_mode == "mutation" and seed.generation_role in {"mutate", "balanced", "experimental"}:
        weight *= 1.20
    if generation_mode == "exploration" and seed.generation_role in {"explore", "experimental"}:
        weight *= 1.35
    return max(weight, 0.001)


def _scorecard_for_seed(seed: TemplateSeed, scorecard: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any]:
    signature = _template_signature(seed)
    return scorecard.get(seed.template_id) or scorecard.get(signature) or {}


def _template_signature(seed: TemplateSeed) -> str:
    return family_hash(seed.template_expression, _seed_settings(seed), field_family=seed.field_family)


def _seed_settings(seed: TemplateSeed) -> dict[str, Any]:
    return {
        "region": seed.preferred_region,
        "universe": seed.preferred_universe,
        "delay": seed.preferred_delay,
        "neutralization": seed.preferred_neutralization,
        "decay": seed.preferred_decay,
        "truncation": seed.preferred_truncation,
        "pasteurization": "ON",
        "nanHandling": "OFF",
        "unitHandling": "VERIFY",
        "language": "FASTEXPR",
        "instrumentType": "EQUITY",
    }


def _mode_plan(max_candidates: int, exploit_share: float, mutation_share: float, exploration_share: float) -> list[str]:
    total = max(exploit_share + mutation_share + exploration_share, 0.001)
    exploit = max(0, round(max_candidates * exploit_share / total))
    mutation = max(0, round(max_candidates * mutation_share / total))
    exploration = max_candidates - exploit - mutation
    plan = ["exploit"] * exploit + ["mutation"] * mutation + ["exploration"] * max(0, exploration)
    return plan or ["exploit"]


def _coerce_seed(row: Mapping[str, Any]) -> TemplateSeed | None:
    required = ["template_id", "template_expression", "economic_theme", "field_family"]
    if any(not _text(row.get(key)) for key in required):
        return None
    return TemplateSeed(
        template_id=_text(row.get("template_id")),
        template_expression=_text(row.get("template_expression")),
        economic_theme=_text(row.get("economic_theme")),
        economic_rationale=_text(row.get("economic_rationale")),
        field_family=_text(row.get("field_family")),
        operator_family=_string_list(row.get("operator_family")),
        default_lookbacks=[int(value) for value in row.get("default_lookbacks", [])],
        parameter_slots={str(key): list(value) if isinstance(value, list) else [value] for key, value in dict(row.get("parameter_slots") or {}).items()},
        preferred_region=_text(row.get("preferred_region")) or "USA",
        preferred_universe=_text(row.get("preferred_universe")) or "TOP3000",
        preferred_delay=int(row.get("preferred_delay", 1)),
        preferred_neutralization=_text(row.get("preferred_neutralization")) or "SUBINDUSTRY",
        preferred_decay=int(row.get("preferred_decay", 0)),
        preferred_truncation=float(row.get("preferred_truncation", 0.08)),
        status=_text(row.get("status")) or "active",
        base_weight=float(row.get("base_weight", 1.0)),
        generation_role=_text(row.get("generation_role")) or "balanced",
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _choose_int(primary: Iterable[Any] | None, secondary: Iterable[Any], fallback: Iterable[int], rng: random.Random) -> int:
    options = [int(value) for value in list(primary or []) + list(secondary or []) if _is_int_like(value)]
    if not options:
        options = list(fallback)
    return int(rng.choice(options))


def _choose_field(field_family: str, rng: random.Random) -> str:
    fields = DEFAULT_FIELDS.get(field_family) or DEFAULT_FIELDS["unknown"]
    return rng.choice(fields)


def _secondary_family(field_family: str) -> str:
    pairs = {
        "analyst_normal_forecast": "price_volume",
        "analyst_quarterly_forecast": "quality_profitability",
        "analyst_yearly_forecast": "quality_profitability",
        "quality_profitability": "analyst_quarterly_forecast",
        "model_qes_score": "analyst_normal_forecast",
        "price_volume": "analyst_normal_forecast",
    }
    return pairs.get(field_family, "price_volume")


def _has_unresolved_placeholder(expression: str) -> bool:
    return bool(re.search(r"\b(FIELD|FIELD_A|FIELD_B|LOOKBACK|SHORT_LOOKBACK|LONG_LOOKBACK|GROUP)\b", expression))


def _normalize_rendered_expression(expression: str) -> str:
    expression = re.sub(r"\s+", " ", expression).strip()
    expression = re.sub(r"\s*([(),+\-*/])\s*", r"\1", expression)
    return expression


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return []


def _unique_ints(values: Iterable[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for value in values:
        number = int(value)
        if number not in seen:
            seen.add(number)
            result.append(number)
    return result


def _is_int_like(value: Any) -> bool:
    try:
        int(value)
        return True
    except (TypeError, ValueError):
        return False


def _number(value: Any) -> float | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    return str(value).strip()


def _sha256_short(value: str, length: int = 20) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _created_at_for_seed(seed: int) -> str:
    return f"1970-01-01T00:00:{seed % 60:02d}Z"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
