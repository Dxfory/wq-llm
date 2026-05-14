"""Planning-only A-B parent sampler for elite seed records."""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ALLOWED_MODES = ["weak_gate", "mild_modifier", "correlation_breaker", "settings_variant"]

COMPATIBLE_PAIR_RULES = (
    ("analyst forecast", "risk/credit score", "risk_filter"),
    ("analyst forecast", "value/valuation", "data_source_perturbation"),
    ("analyst forecast", "quality/profitability", "weak_gate"),
    ("earnings surprise", "price/volume", "regime_condition"),
    ("growth", "quality/profitability", "weak_gate"),
    ("value/valuation", "risk/credit score", "risk_filter"),
    ("model/qes score", "fundamental actual", "correlation_breaker"),
    ("innovation score", "risk/credit score", "risk_filter"),
    ("annual fundamental", "analyst forecast", "data_source_perturbation"),
)


def load_seed_pool(path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = Path(path)
    stats = {
        "missing_file": False,
        "empty_file": False,
        "malformed_lines": 0,
        "duplicate_records_skipped": 0,
        "records_read": 0,
    }
    if not path.exists():
        stats["missing_file"] = True
        return [], stats
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        stats["empty_file"] = True
        return [], stats

    seeds: List[Dict[str, Any]] = []
    seen = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            stats["malformed_lines"] += 1
            continue
        if not isinstance(record, dict):
            stats["malformed_lines"] += 1
            continue
        normalized = normalize_seed(record)
        identity = _seed_identity(normalized)
        if identity in seen:
            stats["duplicate_records_skipped"] += 1
            continue
        seen.add(identity)
        seeds.append(normalized)
    stats["records_read"] = len(seeds)
    return seeds, stats


def load_family_memory(path: str | Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    path = Path(path)
    stats = {"missing_file": False, "malformed_lines": 0, "records_read": 0}
    if not path.exists():
        stats["missing_file"] = True
        return {}, stats
    families: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            stats["malformed_lines"] += 1
            continue
        if not isinstance(record, dict):
            stats["malformed_lines"] += 1
            continue
        key = str(record.get("structure_family_key") or "").strip()
        if key:
            families[key] = record
    stats["records_read"] = len(families)
    return families, stats


def normalize_seed(record: Dict[str, Any]) -> Dict[str, Any]:
    expression = str(record.get("expression") or record.get("template") or "").strip()
    alpha_id = _to_str(record.get("alpha_id"))
    row_id = record.get("source_row_id", record.get("id"))
    field_family = _to_str(record.get("primary_field_family")) or _first_field_family(record) or "unknown"
    structure = _to_str(record.get("structure_family_key")) or f"MISSING_STRUCTURE::{alpha_id or row_id or expression}"
    return {
        **record,
        "seed_id": _seed_id(record),
        "source_row_id": row_id,
        "alpha_id": alpha_id,
        "expression": expression,
        "structure_family_key": structure,
        "primary_field_family": field_family,
        "quality_score": _to_float(record.get("quality_score")),
        "sharpe": _to_float(record.get("sharpe")),
        "operators": list(record.get("operators") or []),
        "lookbacks": list(record.get("lookbacks") or []),
    }


def sample_ab_pairs(
    seeds: Sequence[Dict[str, Any]],
    *,
    family_memory: Optional[Dict[str, Dict[str, Any]]] = None,
    max_pairs: int = 50,
    max_parent_use: int = 3,
    min_a_score: Optional[float] = None,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    usable = [normalize_seed(item) for item in seeds if isinstance(item, dict)]

    stats = {
        "elite_seeds_read": len(usable),
        "pairs_written": 0,
        "skipped_same_family_pairs": 0,
        "skipped_exact_duplicate_pairs": 0,
    }
    if len(usable) < 2 or max_pairs <= 0 or max_parent_use <= 0:
        return [], stats

    has_different_structure_alternative = len({item["structure_family_key"] for item in usable}) > 1
    candidates = []
    for i, left in enumerate(usable):
        for right in usable[i + 1 :]:
            if _is_exact_duplicate_pair(left, right):
                stats["skipped_exact_duplicate_pairs"] += 1
                continue
            if has_different_structure_alternative and left["structure_family_key"] == right["structure_family_key"]:
                stats["skipped_same_family_pairs"] += 1
                continue
            a_seed, b_seed = _order_as_a_b(left, right)
            if min_a_score is not None and _strength(a_seed) < min_a_score:
                continue
            candidates.append(_candidate(a_seed, b_seed, rng.random()))

    candidates.sort(key=lambda item: item["rank"], reverse=True)
    use_counts: Dict[str, int] = {}
    seen_pairs = set()
    plans: List[Dict[str, Any]] = []
    created_at = _created_at_for_seed(seed)
    for candidate in candidates:
        if len(plans) >= max_pairs:
            break
        a_seed = candidate["a_seed"]
        b_seed = candidate["b_seed"]
        a_key = _seed_identity(a_seed)
        b_key = _seed_identity(b_seed)
        pair_key = tuple(sorted((a_key, b_key)))
        if pair_key in seen_pairs:
            continue
        if use_counts.get(a_key, 0) >= max_parent_use or use_counts.get(b_key, 0) >= max_parent_use:
            continue
        seen_pairs.add(pair_key)
        use_counts[a_key] = use_counts.get(a_key, 0) + 1
        use_counts[b_key] = use_counts.get(b_key, 0) + 1
        plans.append(_pair_record(len(plans) + 1, a_seed, b_seed, candidate, created_at))

    stats["pairs_written"] = len(plans)
    return plans, stats


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    os.replace(tmp_path, out_path)
    return out_path


def _candidate(a_seed: Dict[str, Any], b_seed: Dict[str, Any], tie_breaker: float) -> Dict[str, Any]:
    compatible, purpose = _compatible_purpose(a_seed["primary_field_family"], b_seed["primary_field_family"])
    different_family = a_seed["primary_field_family"] != b_seed["primary_field_family"]
    different_operators = set(a_seed.get("operators", [])) != set(b_seed.get("operators", []))
    different_lookbacks = set(a_seed.get("lookbacks", [])) != set(b_seed.get("lookbacks", []))
    score = (
        _strength(a_seed) * 2.0
        + _strength(b_seed) * 0.5
        + (2.0 if compatible else 0.0)
        + (1.0 if different_family else 0.0)
        + (0.3 if different_operators else 0.0)
        + (0.2 if different_lookbacks else 0.0)
        + tie_breaker * 0.001
    )
    return {
        "a_seed": a_seed,
        "b_seed": b_seed,
        "purpose": purpose,
        "compatible": compatible,
        "rank": score,
    }


def _pair_record(
    index: int,
    a_seed: Dict[str, Any],
    b_seed: Dict[str, Any],
    candidate: Dict[str, Any],
    created_at: str,
) -> Dict[str, Any]:
    tag_pair = f"{a_seed['primary_field_family']} + {b_seed['primary_field_family']}"
    reason_bits = [
        "A selected as stronger main signal carrier",
        "B selected as weak modifier candidate",
    ]
    if a_seed["structure_family_key"] != b_seed["structure_family_key"]:
        reason_bits.append("different structure families")
    if a_seed["primary_field_family"] != b_seed["primary_field_family"]:
        reason_bits.append("heterogeneous field families")
    if candidate["compatible"]:
        reason_bits.append("matches compatible economic tag pair")
    return {
        "pair_id": f"ab_pair_{index:04d}",
        "a_seed_id": a_seed.get("seed_id"),
        "b_seed_id": b_seed.get("seed_id"),
        "a_source_row_id": a_seed.get("source_row_id"),
        "b_source_row_id": b_seed.get("source_row_id"),
        "a_alpha_id": a_seed.get("alpha_id"),
        "b_alpha_id": b_seed.get("alpha_id"),
        "a_expression": a_seed.get("expression"),
        "b_expression": b_seed.get("expression"),
        "a_structure_family_key": a_seed.get("structure_family_key"),
        "b_structure_family_key": b_seed.get("structure_family_key"),
        "a_primary_field_family": a_seed.get("primary_field_family"),
        "b_primary_field_family": b_seed.get("primary_field_family"),
        "a_quality_score": a_seed.get("quality_score"),
        "b_quality_score": b_seed.get("quality_score"),
        "a_sharpe": a_seed.get("sharpe"),
        "b_sharpe": b_seed.get("sharpe"),
        "tag_pair": tag_pair,
        "purpose": candidate["purpose"],
        "allowed_modes": list(ALLOWED_MODES),
        "reason": "; ".join(reason_bits),
        "created_at": created_at,
    }


def _compatible_purpose(a_family: str, b_family: str) -> Tuple[bool, str]:
    left = _family_group(a_family)
    right = _family_group(b_family)
    for rule_a, rule_b, purpose in COMPATIBLE_PAIR_RULES:
        if {left, right} == {rule_a, rule_b}:
            return True, purpose
    if "risk/credit score" in {left, right}:
        return False, "risk_filter"
    if "price/volume" in {left, right}:
        return False, "regime_condition"
    if left != right:
        return False, "correlation_breaker"
    return False, "diversity_pair"


def _family_group(family: str) -> str:
    text = str(family or "unknown").lower()
    if "analyst" in text and "forecast" in text:
        return "analyst forecast"
    if text == "actual/value/fundamental actual":
        return "fundamental actual"
    return text


def _order_as_a_b(left: Dict[str, Any], right: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if _strength(left) >= _strength(right):
        return left, right
    return right, left


def _strength(seed: Dict[str, Any]) -> float:
    quality = _to_float(seed.get("quality_score"))
    sharpe = _to_float(seed.get("sharpe"))
    if quality is not None:
        return quality
    if sharpe is not None:
        return sharpe
    return 0.0


def _is_exact_duplicate_pair(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    if left.get("alpha_id") and left.get("alpha_id") == right.get("alpha_id"):
        return True
    if left.get("expression") and left.get("expression") == right.get("expression"):
        return True
    return False


def _seed_identity(seed: Dict[str, Any]) -> str:
    if seed.get("alpha_id"):
        return f"alpha:{seed['alpha_id']}"
    if seed.get("expression"):
        return f"expr:{seed['expression']}"
    if seed.get("source_row_id") is not None:
        return f"row:{seed['source_row_id']}"
    return f"seed:{id(seed)}"


def _seed_id(record: Dict[str, Any]) -> str:
    if record.get("alpha_id"):
        return str(record["alpha_id"])
    row_id = record.get("source_row_id", record.get("id"))
    if row_id is not None:
        return f"row_{row_id}"
    expression = str(record.get("expression") or record.get("template") or "")
    return f"expr_{abs(hash(expression))}"


def _first_field_family(record: Dict[str, Any]) -> Optional[str]:
    families = record.get("field_families")
    if isinstance(families, list) and families:
        return str(families[0])
    return None


def _to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_str(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    return str(value)


def _created_at_for_seed(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()
