"""Planning-only A-B hybrid candidate planner."""

from __future__ import annotations

import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


SUPPORTED_MODES = ("weak_gate", "mild_modifier", "correlation_breaker", "settings_variant")
FORBIDDEN_FINAL_OPERATORS = (
    "trade_when",
    "group_",
    "reduce_",
    "vec_",
    "bucket",
    "self_corr",
    "ts_backfill",
    "power",
    "signed_power",
    "quantile",
)


def load_pair_plan(path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = Path(path)
    stats = {
        "missing_file": False,
        "empty_file": False,
        "malformed_lines": 0,
        "duplicate_pairs_skipped": 0,
        "records_read": 0,
    }
    if not path.exists():
        stats["missing_file"] = True
        return [], stats
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        stats["empty_file"] = True
        return [], stats

    records: List[Dict[str, Any]] = []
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
        normalized = normalize_pair_record(record)
        pair_identity = _pair_identity(normalized)
        if pair_identity in seen:
            stats["duplicate_pairs_skipped"] += 1
            continue
        seen.add(pair_identity)
        records.append(normalized)
    stats["records_read"] = len(records)
    return records, stats


def normalize_pair_record(record: Dict[str, Any]) -> Dict[str, Any]:
    allowed_modes = record.get("allowed_modes")
    if not isinstance(allowed_modes, list) or not allowed_modes:
        allowed_modes = list(SUPPORTED_MODES)
    return {
        **record,
        "pair_id": str(record.get("pair_id") or _stable_hash(record)),
        "a_expression": str(record.get("a_expression") or "").strip(),
        "b_expression": str(record.get("b_expression") or "").strip(),
        "a_seed_id": _to_str(record.get("a_seed_id") or record.get("a_alpha_id") or record.get("a_source_row_id")),
        "b_seed_id": _to_str(record.get("b_seed_id") or record.get("b_alpha_id") or record.get("b_source_row_id")),
        "allowed_modes": [mode for mode in allowed_modes if mode in SUPPORTED_MODES],
        "purpose": str(record.get("purpose") or "diversity_pair"),
        "tag_pair": str(record.get("tag_pair") or ""),
    }


def plan_hybrid_candidates(
    pair_records: Sequence[Dict[str, Any]],
    *,
    modes: Sequence[str] = SUPPORTED_MODES,
    max_candidates: int = 100,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    requested_modes = [mode for mode in modes if mode in SUPPORTED_MODES]
    stats = {
        "pair_records_read": len(pair_records),
        "hybrid_candidates_written": 0,
        "duplicate_candidates_skipped": 0,
        "skipped_missing_a_expression": 0,
        "skipped_missing_b_expression": 0,
    }
    if not requested_modes or max_candidates <= 0:
        return [], stats

    candidates: List[Dict[str, Any]] = []
    seen = set()
    created_at = _created_at_for_seed(seed)
    pair_order = [normalize_pair_record(record) for record in pair_records if isinstance(record, dict)]
    rng.shuffle(pair_order)
    for pair in pair_order:
        if not pair["a_expression"]:
            stats["skipped_missing_a_expression"] += 1
            continue
        if not pair["b_expression"]:
            stats["skipped_missing_b_expression"] += 1
            continue
        allowed = set(pair.get("allowed_modes") or SUPPORTED_MODES)
        for mode in requested_modes:
            if len(candidates) >= max_candidates:
                break
            if mode not in allowed:
                continue
            candidate = _candidate_for_mode(pair, mode, created_at)
            dedup_key = (candidate["pair_id"], candidate["mode"], candidate["expression_template"])
            if dedup_key in seen:
                stats["duplicate_candidates_skipped"] += 1
                continue
            seen.add(dedup_key)
            candidate["candidate_id"] = _candidate_id(candidate, seed)
            candidates.append(candidate)
        if len(candidates) >= max_candidates:
            break
    candidates.sort(key=lambda item: item["candidate_id"])
    stats["hybrid_candidates_written"] = len(candidates)
    return candidates, stats


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(out_path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    os.replace(temp_path, out_path)
    return out_path


def _candidate_for_mode(pair: Dict[str, Any], mode: str, created_at: str) -> Dict[str, Any]:
    if mode == "weak_gate":
        purpose = "B controls whether or how strongly A is used."
        expression_template = (
            "PLANNING_ONLY weak_gate: preserve A as main signal; use a normalized/ranked view of B "
            "as a weak gate or sample filter. if_else may be considered later only after safety review."
        )
        expected = "May reduce noisy periods or regime exposure while preserving A."
        risk = "Planning note only; no trade_when or final conditional expression emitted."
    elif mode == "mild_modifier":
        purpose = "B slightly modifies A's output distribution."
        expression_template = (
            "PLANNING_ONLY mild_modifier: preserve A; consider a tiny auxiliary B influence "
            "with weight in the 0.03 to 0.10 range. Avoid large multipliers and aggressive A+B or A*B."
        )
        expected = "May shift output distribution mildly without making B the main signal."
        risk = "Requires later resolver and safety gates before any expression exists."
    elif mode == "correlation_breaker":
        purpose = "B changes output distribution slightly to reduce same-family correlation."
        expression_template = (
            "PLANNING_ONLY correlation_breaker: preserve A; use B only as an auxiliary "
            "correlation-breaker through mild ranking, neutralization, or distribution-shape ideas."
        )
        expected = "May reduce self-correlation while keeping A as signal carrier."
        risk = "Do not use if B overwhelms A or increases operator complexity too much."
    else:
        purpose = "No expression mixing; propose settings changes for A based on B family."
        expression_template = (
            "PLANNING_ONLY settings_variant: do not mix expressions; test A under settings variants "
            "informed by B's field family and risk profile."
        )
        expected = "May lower correlation through settings rather than expression crossover."
        risk = "Settings require separate simulation plan; no expression candidate emitted."

    return {
        "candidate_id": "",
        "pair_id": pair["pair_id"],
        "parent_a": _parent_summary(pair, "a"),
        "parent_b": _parent_summary(pair, "b"),
        "a_expression": pair["a_expression"],
        "b_expression": pair["b_expression"],
        "mode": mode,
        "purpose": purpose,
        "expression_template": expression_template,
        "resolved_expression": None,
        "settings_plan": _settings_plan(pair) if mode == "settings_variant" else None,
        "safety_status": "planned_only",
        "status": "planned",
        "risk_notes": risk,
        "expected_effect": expected,
        "reason": _reason(pair, mode),
        "created_at": created_at,
    }


def _settings_plan(pair: Dict[str, Any]) -> Dict[str, Any]:
    b_family = str(pair.get("b_primary_field_family") or "").lower()
    neutralization = "test sector and industry neutralization variants"
    decay = "test nearby decay values around A's current baseline"
    truncation = "test conservative truncation changes"
    if "risk" in b_family:
        neutralization = "test stronger neutralization to reduce risk exposure"
        truncation = "test slightly tighter truncation"
    elif "price/volume" in b_family:
        decay = "test shorter and medium decay variants for regime sensitivity"
    elif "model" in b_family or "qes" in b_family:
        truncation = "test conservative truncation due to model-field overfitting risk"
    return {
        "neutralization": neutralization,
        "decay": decay,
        "truncation": truncation,
    }


def _parent_summary(pair: Dict[str, Any], side: str) -> Dict[str, Any]:
    return {
        "seed_id": pair.get(f"{side}_seed_id"),
        "source_row_id": pair.get(f"{side}_source_row_id"),
        "alpha_id": pair.get(f"{side}_alpha_id"),
        "structure_family_key": pair.get(f"{side}_structure_family_key"),
        "primary_field_family": pair.get(f"{side}_primary_field_family"),
        "quality_score": pair.get(f"{side}_quality_score"),
        "sharpe": pair.get(f"{side}_sharpe"),
    }


def _reason(pair: Dict[str, Any], mode: str) -> str:
    base = [
        "A remains the main signal carrier",
        "B remains auxiliary",
        f"mode={mode}",
    ]
    if pair.get("tag_pair"):
        base.append(f"tag_pair={pair['tag_pair']}")
    if pair.get("reason"):
        base.append(str(pair["reason"]))
    return "; ".join(base)


def _candidate_id(candidate: Dict[str, Any], seed: Optional[int]) -> str:
    raw = "|".join(
        [
            str(seed if seed is not None else "no_seed"),
            candidate["pair_id"],
            candidate["mode"],
            candidate["expression_template"],
        ]
    )
    return "ab_hybrid_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _pair_identity(record: Dict[str, Any]) -> str:
    if record.get("pair_id"):
        return str(record["pair_id"])
    raw = "|".join(
        [
            str(record.get("a_seed_id") or record.get("a_alpha_id") or record.get("a_expression") or ""),
            str(record.get("b_seed_id") or record.get("b_alpha_id") or record.get("b_expression") or ""),
        ]
    )
    return raw


def _stable_hash(record: Dict[str, Any]) -> str:
    raw = json.dumps(record, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _to_str(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    return str(value)


def _created_at_for_seed(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()
