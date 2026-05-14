"""Feature-flagged controlled mutation engine sidecar.

This module does not integrate with generation.  It reads sidecar memory files,
builds conservative mutation candidates, and returns safe expressions only when
WQ_MUTATION_ENGINE=1.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


PHASE_C_MUTATION_OPERATORS = {
    "ts_rank",
    "ts_delta",
    "ts_mean",
    "ts_zscore",
    "ts_std_dev",
    "ts_min",
    "ts_max",
    "ts_corr",
    "ts_covariance",
    "ts_regression",
}
UNARY_TS_OPERATORS = {
    "ts_rank",
    "ts_delta",
    "ts_mean",
    "ts_zscore",
    "ts_std_dev",
    "ts_min",
    "ts_max",
}
BINARY_TS_OPERATORS = {"ts_corr", "ts_covariance", "ts_regression"}
HEAVY_TS_OPERATORS = BINARY_TS_OPERATORS
ALLOWED_WRAPPERS = {"rank", "zscore", "scale"}
VALID_LOOKBACKS = (5, 10, 20, 30, 60)
BLOCKED_OPERATORS = {
    "self_corr",
    "ts_backfill",
    "bucket",
    "trade_when",
    "power",
    "signed_power",
    "quantile",
    "ts_add",
    "ts_subtract",
    "ts_multiply",
    "ts_divide",
    "ts_log",
    "ts_sqrt",
}
BLOCKED_PREFIXES = ("reduce_", "group_", "vec_")
PLACEHOLDER_RE = re.compile(r"\b(OPERATOR\d*|DATA_FIELD\d*)\b", re.IGNORECASE)


@dataclass(frozen=True)
class MutationCandidate:
    expression: str
    source_expression: str
    mutation_type: str
    source_quality_tag: str = ""
    source_alpha_id: str = ""


@dataclass
class MutationSeed:
    expression: str
    quality_tag: str
    sharpe: Optional[float]
    operators: List[str]
    fields: List[str]
    lookbacks: List[int]
    template_family: str
    field_families: List[str]
    alpha_id: str = ""


def is_mutation_engine_enabled() -> bool:
    return os.getenv("WQ_MUTATION_ENGINE", "").strip().lower() in {"1", "true", "yes", "y", "on"}


def parse_mutation_share() -> float:
    raw = os.getenv("WQ_MUTATION_SHARE")
    if raw is None or str(raw).strip() == "":
        return 0.20
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return 0.20
    if value < 0 or value > 0.50:
        return 0.20
    return value


def default_memory_dir() -> Path:
    return Path(os.getenv("WQ_ALPHA_MEMORY_DIR", "generation_two/memory"))


def canonicalize_expression(expression: str) -> str:
    return re.sub(r"\s+", "", str(expression or "")).lower()


def expression_hash(expression: str) -> str:
    canonical = canonicalize_expression(expression)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16] if canonical else ""


class ControlledMutationEngine:
    """Standalone mutation engine guarded by WQ_MUTATION_ENGINE."""

    def __init__(self, memory_dir: Path | str = None):
        self.memory_dir = Path(memory_dir) if memory_dir is not None else default_memory_dir()
        self.memory_path = Path(os.getenv("WQ_ALPHA_MEMORY_BANK_PATH", str(self.memory_dir / "alpha_memory_bank.jsonl")))
        self.bad_patterns_path = Path(os.getenv("WQ_BAD_PATTERNS_PATH", str(self.memory_dir / "bad_patterns.jsonl")))
        self.memory_records: List[Dict[str, Any]] = []
        self.bad_patterns: List[Dict[str, Any]] = []
        self.memory_hashes: Set[str] = set()
        self.bad_operator_values: Set[str] = set()
        self.bad_field_values: Set[str] = set()
        self.bad_lookback_values: Set[str] = set()
        self.bad_template_family_values: Set[str] = set()
        self.bad_operator_field_values: Set[Tuple[str, str]] = set()
        self.loaded = False

    def load_memory(self) -> "ControlledMutationEngine":
        if self.loaded:
            return self
        self.loaded = True
        if not is_mutation_engine_enabled():
            return self

        _increment_stat("mutation_engine_enabled")
        self.memory_records = _read_jsonl(self.memory_path)
        self.bad_patterns = _read_jsonl(self.bad_patterns_path)
        _increment_stat("mutation_memory_loaded")
        _increment_stat("mutation_memory_records", len(self.memory_records))
        for record in self.memory_records:
            expression = _record_expression(record)
            if expression:
                self.memory_hashes.add(expression_hash(expression))
        self._load_bad_patterns()
        return self

    def select_seeds(self, limit: int = 20) -> List[MutationSeed]:
        if not is_mutation_engine_enabled():
            return []
        self.load_memory()
        seeds = []
        for record in self.memory_records:
            seed = _seed_from_record(record)
            if not seed:
                continue
            if not self.is_safe_expression(seed.expression):
                _increment_stat("mutation_rejected_unsafe")
                continue
            if seed.quality_tag not in {"elite", "promising", "reverse_candidate"}:
                continue
            if seed.quality_tag == "reverse_candidate" and not _seed_allows_reverse(seed):
                _increment_stat("mutation_seed_too_weak_rejected")
                continue
            if seed.quality_tag != "reverse_candidate" and not _seed_allows_any_positive_mutation(seed):
                _increment_stat("mutation_seed_too_weak_rejected")
                continue
            if _seed_has_heavy_operator(seed) and not _seed_allows_heavy_mutation(seed):
                _increment_stat("mutation_heavy_seed_threshold_rejected")
                continue
            seeds.append(seed)

        seeds.sort(key=_seed_priority)
        selected = seeds[: max(0, int(limit or 0))]
        if selected:
            _increment_stat("mutation_seed_selected", len(selected))
        for seed in selected:
            if seed.quality_tag == "elite":
                _increment_stat("mutation_elite_seed_used")
                _increment_stat("mutation_elite_seed_selected")
            elif seed.quality_tag == "promising":
                _increment_stat("mutation_promising_seed_used")
                _increment_stat("mutation_positive_seed_selected")
            elif seed.quality_tag == "reverse_candidate":
                _increment_stat("mutation_reverse_seed_seen")
                _increment_stat("mutation_reverse_candidate_selected")
        return selected

    def generate_candidates(
        self,
        limit: int = 20,
        compatible_fields: Optional[Sequence[Dict[str, Any] | str]] = None,
        allow_reverse: bool = False,
        include_wrappers: bool = True,
    ) -> List[MutationCandidate]:
        if not is_mutation_engine_enabled():
            return []

        self.load_memory()
        candidates: List[MutationCandidate] = []
        seen_hashes: Set[str] = set()
        field_pool = _normalize_field_pool(compatible_fields)

        seeds = self.select_seeds(limit=max(limit * 3, 20))
        if not seeds:
            _increment_stat("mutation_quality_fallback_to_economic_base")
            return []

        for seed in seeds:
            proposals: List[Tuple[str, str]] = []
            if seed.quality_tag == "reverse_candidate":
                _increment_stat("mutation_reverse_seed_seen")
                reverse_expr = self._mutate_reverse(seed.expression, allow_reverse=allow_reverse)
                if reverse_expr:
                    proposals.append((reverse_expr, "reverse"))
            else:
                if _seed_allows_light_lookback_mutation(seed):
                    proposals.extend((expr, "lookback") for expr in self._mutate_lookbacks(seed.expression))
                if _seed_allows_ordinary_mutation(seed):
                    proposals.extend((expr, "operator") for expr in self._mutate_operators(seed.expression))
                    proposals.extend((expr, "field") for expr in self._mutate_fields(seed.expression, seed, field_pool))
                    if include_wrappers:
                        proposals.extend((expr, "wrapper") for expr in self._mutate_wrappers(seed.expression))

            for expression, mutation_type in proposals:
                if not expression:
                    continue
                if _candidate_has_heavy_operator(expression) and not _seed_allows_heavy_mutation(seed):
                    _increment_stat("mutation_heavy_seed_threshold_rejected")
                    continue
                if mutation_type == "reverse" and not _seed_allows_reverse(seed):
                    _increment_stat("mutation_seed_too_weak_rejected")
                    continue
                if not self.is_safe_expression(expression, allow_reverse=allow_reverse):
                    _increment_stat("mutation_rejected_unsafe")
                    continue
                candidate_hash = expression_hash(expression)
                if candidate_hash in self.memory_hashes or candidate_hash in seen_hashes:
                    _increment_stat("mutation_duplicate_skipped")
                    continue
                if self._matches_bad_patterns(expression, seed):
                    _increment_stat("mutation_bad_pattern_skipped")
                    continue
                seen_hashes.add(candidate_hash)
                candidates.append(
                    MutationCandidate(
                        expression=expression,
                        source_expression=seed.expression,
                        mutation_type=mutation_type,
                        source_quality_tag=seed.quality_tag,
                        source_alpha_id=seed.alpha_id,
                    )
                )
                _record_mutation_type(mutation_type)
                if len(candidates) >= limit:
                    return candidates
        if not candidates:
            _increment_stat("mutation_quality_fallback_to_economic_base")
        return candidates

    def is_safe_expression(self, expression: str, allow_reverse: bool = False) -> bool:
        return is_safe_mutation_expression(expression, allow_reverse=allow_reverse)

    def _load_bad_patterns(self):
        for pattern in self.bad_patterns:
            if not isinstance(pattern, dict):
                continue
            scope = str(pattern.get("pattern_scope") or pattern.get("scope") or "").strip().lower()
            value = pattern.get("pattern_value", pattern.get("value"))
            if value is None:
                continue
            value_text = str(value).strip()
            if not value_text:
                continue
            if scope in {"operator", "operator_family"}:
                self.bad_operator_values.add(value_text.lower())
            elif scope == "field":
                self.bad_field_values.add(value_text)
            elif scope == "lookback":
                self.bad_lookback_values.add(value_text)
            elif scope == "template_family":
                self.bad_template_family_values.add(value_text.lower())
            elif scope in {"operator_field", "operator-field", "operator_field_combination"}:
                parts = re.split(r"[:|,]\s*", value_text)
                if len(parts) >= 2:
                    self.bad_operator_field_values.add((parts[0].strip().lower(), parts[1].strip()))

    def _matches_bad_patterns(self, expression: str, seed: MutationSeed) -> bool:
        operators = extract_operator_names(expression)
        fields = extract_field_names(expression)
        lookbacks = {str(value) for value in extract_lookbacks(expression)}
        if any(operator in self.bad_operator_values for operator in operators):
            return True
        if any(field in self.bad_field_values for field in fields):
            return True
        if lookbacks & self.bad_lookback_values:
            return True
        if seed.template_family and seed.template_family.lower() in self.bad_template_family_values:
            return True
        for operator in operators:
            for field in fields:
                if (operator, field) in self.bad_operator_field_values:
                    return True
        return False

    def _mutate_lookbacks(self, expression: str) -> List[str]:
        lookbacks = extract_lookbacks(expression)
        if not lookbacks:
            return []
        outputs = []
        for current in sorted(set(lookbacks)):
            for replacement in VALID_LOOKBACKS:
                if replacement == current:
                    continue
                mutated = re.sub(rf"(?<![\w.]){current}(?![\w.])", str(replacement), expression, count=1)
                if mutated != expression:
                    outputs.append(mutated)
        return outputs

    def _mutate_operators(self, expression: str) -> List[str]:
        operators = [operator for operator in extract_operator_names(expression) if operator in PHASE_C_MUTATION_OPERATORS]
        if not operators:
            return []
        outputs = []
        for operator in sorted(set(operators)):
            family = UNARY_TS_OPERATORS if operator in UNARY_TS_OPERATORS else BINARY_TS_OPERATORS
            for replacement in sorted(family):
                if replacement == operator:
                    continue
                mutated = re.sub(rf"\b{re.escape(operator)}\s*\(", f"{replacement}(", expression, count=1)
                if mutated != expression:
                    outputs.append(mutated)
        return outputs

    def _mutate_wrappers(self, expression: str) -> List[str]:
        if not self.is_safe_expression(expression):
            return []
        return [f"{wrapper}({expression})" for wrapper in sorted(ALLOWED_WRAPPERS)]

    def _mutate_reverse(self, expression: str, allow_reverse: bool = False) -> str:
        if not allow_reverse:
            return ""
        candidate = f"reverse({expression})"
        return candidate if self.is_safe_expression(candidate, allow_reverse=True) else ""

    def _mutate_fields(self, expression: str, seed: MutationSeed, field_pool: List[Dict[str, str]]) -> List[str]:
        if not field_pool or not seed.fields:
            return []
        outputs = []
        by_family: Dict[str, List[str]] = {}
        for field in field_pool:
            if _is_event_field(field):
                continue
            by_family.setdefault(field["family"], []).append(field["id"])
        seed_families = seed.field_families or [_infer_field_family(field) for field in seed.fields]
        for field_id, family in zip(seed.fields, seed_families):
            for replacement in sorted(by_family.get(family, [])):
                if replacement == field_id:
                    continue
                mutated = re.sub(rf"\b{re.escape(field_id)}\b", replacement, expression, count=1)
                if mutated != expression:
                    outputs.append(mutated)
        return outputs


def is_safe_mutation_expression(expression: str, allow_reverse: bool = False) -> bool:
    expression = str(expression or "").strip()
    if not expression or PLACEHOLDER_RE.search(expression):
        return False
    if not _balanced_parentheses(expression):
        return False
    operators = extract_operator_names(expression)
    if not operators:
        return False
    allowed = set(PHASE_C_MUTATION_OPERATORS) | set(ALLOWED_WRAPPERS)
    if allow_reverse:
        allowed.add("reverse")
    for operator in operators:
        if operator in BLOCKED_OPERATORS:
            return False
        if operator.startswith(BLOCKED_PREFIXES):
            return False
        if operator.startswith("ts_") and operator not in PHASE_C_MUTATION_OPERATORS:
            return False
        if operator not in allowed:
            return False
    for operator, args in iter_calls(expression):
        if operator in UNARY_TS_OPERATORS and (len(args) != 2 or _to_int(args[1]) not in VALID_LOOKBACKS):
            return False
        if operator in BINARY_TS_OPERATORS and (len(args) != 3 or _to_int(args[2]) not in VALID_LOOKBACKS):
            return False
        if operator in ALLOWED_WRAPPERS and len(args) != 1:
            return False
        if operator == "reverse" and (not allow_reverse or len(args) != 1):
            return False
    return not any(_looks_event_field(field) for field in extract_field_names(expression))


def extract_operator_names(expression: str) -> List[str]:
    return [
        match.group(1).lower()
        for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression or "")
        if not match.group(1).upper().startswith(("OPERATOR", "DATA_FIELD"))
    ]


def extract_lookbacks(expression: str) -> List[int]:
    lookbacks = []
    for operator, args in iter_calls(expression):
        index = 1 if operator in UNARY_TS_OPERATORS else 2 if operator in BINARY_TS_OPERATORS else None
        if index is not None and len(args) > index:
            value = _to_int(args[index])
            if value is not None:
                lookbacks.append(value)
    return lookbacks


def extract_field_names(expression: str) -> List[str]:
    tokens = re.findall(r"\b[a-z][a-z0-9_]{2,}\b", expression or "", flags=re.IGNORECASE)
    operators = set(extract_operator_names(expression)) | set(ALLOWED_WRAPPERS) | {"reverse"}
    fields = []
    for token in tokens:
        lowered = token.lower()
        if lowered in operators or lowered in PHASE_C_MUTATION_OPERATORS:
            continue
        if lowered in {"nan", "inf", "true", "false"}:
            continue
        fields.append(token)
    return list(dict.fromkeys(fields))


def iter_calls(expression: str):
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression or ""):
        name = match.group(1).lower()
        args = _extract_call_args(expression, match.end())
        if args is not None:
            yield name, args


def _extract_call_args(expression: str, start: int) -> Optional[List[str]]:
    depth = 1
    current = []
    args = []
    i = start
    while i < len(expression) and depth > 0:
        char = expression[i]
        if char == "(":
            depth += 1
            current.append(char)
        elif char == ")":
            depth -= 1
            if depth == 0:
                arg = "".join(current).strip()
                if arg:
                    args.append(arg)
                break
            current.append(char)
        elif char == "," and depth == 1:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        i += 1
    return args if depth == 0 else None


def _seed_from_record(record: Dict[str, Any]) -> Optional[MutationSeed]:
    if not isinstance(record, dict):
        return None
    expression = _record_expression(record)
    if not expression:
        return None
    metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    features = record.get("features") if isinstance(record.get("features"), dict) else {}
    labels = record.get("labels") if isinstance(record.get("labels"), dict) else {}
    quality_tag = str(
        record.get("quality_tag")
        or labels.get("quality_tag")
        or record.get("tag")
        or ""
    ).strip().lower()
    reverse_candidate = bool(record.get("reverse_candidate") or labels.get("reverse_candidate"))
    sharpe = _to_float(metrics.get("sharpe", record.get("sharpe")))
    if reverse_candidate and not quality_tag:
        quality_tag = "reverse_candidate"
    operators = [str(value).lower() for value in (features.get("operators") or record.get("operators") or [])]
    fields = [str(value).strip() for value in (features.get("fields") or record.get("fields") or []) if str(value).strip()]
    lookbacks = [
        value for value in (_to_int(item) for item in (features.get("lookbacks") or record.get("lookbacks") or []))
        if value is not None
    ]
    template_family = str(features.get("template_family") or record.get("template_family") or "").strip().lower()
    field_families = [
        str(value).strip().lower()
        for value in (features.get("field_families") or record.get("field_families") or [])
        if str(value).strip()
    ]
    if not operators:
        operators = extract_operator_names(expression)
    if not fields:
        fields = extract_field_names(expression)
    if not lookbacks:
        lookbacks = extract_lookbacks(expression)
    if not field_families:
        field_families = [_infer_field_family(field) for field in fields]
    return MutationSeed(
        expression=expression,
        quality_tag=quality_tag or "unknown",
        sharpe=sharpe,
        operators=operators,
        fields=fields,
        lookbacks=lookbacks,
        template_family=template_family,
        field_families=field_families,
        alpha_id=str(record.get("alpha_id") or ""),
    )


def _record_expression(record: Dict[str, Any]) -> str:
    return str(record.get("expression") or record.get("alpha_expression") or record.get("template") or "").strip()


def _seed_priority(seed: MutationSeed):
    tag_rank = {"elite": 0, "promising": 1, "reverse_candidate": 2}.get(seed.quality_tag, 9)
    if seed.quality_tag == "reverse_candidate":
        sharpe_rank = seed.sharpe if seed.sharpe is not None else 0
    else:
        sharpe_rank = -(seed.sharpe if seed.sharpe is not None else 0)
    return tag_rank, sharpe_rank, seed.expression


def _seed_sharpe(seed: MutationSeed) -> float:
    return seed.sharpe if seed.sharpe is not None else float("-inf")


def _seed_is_elite(seed: MutationSeed) -> bool:
    return seed.quality_tag == "elite"


def _seed_allows_ordinary_mutation(seed: MutationSeed) -> bool:
    if seed.quality_tag == "reverse_candidate":
        return False
    sharpe = _seed_sharpe(seed)
    return sharpe >= 1.0 or _seed_is_elite(seed)


def _seed_allows_light_lookback_mutation(seed: MutationSeed) -> bool:
    if seed.quality_tag == "reverse_candidate":
        return False
    sharpe = _seed_sharpe(seed)
    if sharpe < 0:
        return False
    return sharpe >= 0.7 or _seed_is_elite(seed)


def _seed_allows_any_positive_mutation(seed: MutationSeed) -> bool:
    return _seed_allows_ordinary_mutation(seed) or _seed_allows_light_lookback_mutation(seed)


def _seed_allows_reverse(seed: MutationSeed) -> bool:
    return seed.quality_tag == "reverse_candidate" and seed.sharpe is not None and seed.sharpe <= -1.0


def _seed_has_heavy_operator(seed: MutationSeed) -> bool:
    return any(operator in HEAVY_TS_OPERATORS for operator in seed.operators)


def _candidate_has_heavy_operator(expression: str) -> bool:
    return any(operator in HEAVY_TS_OPERATORS for operator in extract_operator_names(expression))


def _seed_allows_heavy_mutation(seed: MutationSeed) -> bool:
    sharpe = _seed_sharpe(seed)
    return sharpe >= 1.2 or (_seed_is_elite(seed) and sharpe >= 1.0)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    try:
        if not path.exists():
            return records
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except OSError:
        return []
    return records


def _normalize_field_pool(fields: Optional[Sequence[Dict[str, Any] | str]]) -> List[Dict[str, str]]:
    normalized = []
    for field in fields or []:
        if isinstance(field, dict):
            field_id = str(field.get("id") or field.get("field_id") or field.get("name") or "").strip()
            family = str(field.get("family") or field.get("field_family") or _infer_field_family(field_id)).strip().lower()
            event = str(field.get("is_event_input") or field.get("event_input") or field.get("isEventInput") or "").lower() in {"1", "true", "yes", "y"}
        else:
            field_id = str(field or "").strip()
            family = _infer_field_family(field_id)
            event = False
        if field_id:
            normalized.append({"id": field_id, "family": family, "is_event_input": "1" if event else ""})
    return normalized


def _is_event_field(field: Dict[str, str]) -> bool:
    return str(field.get("is_event_input") or "").lower() in {"1", "true", "yes", "y"} or _looks_event_field(field.get("id", ""))


def _looks_event_field(field_id: str) -> bool:
    text = str(field_id or "").lower()
    return any(token in text for token in ("event", "events", "timestamp", "arrival_time"))


def _infer_field_family(field_id: str) -> str:
    text = str(field_id or "").lower()
    if any(token in text for token in ("sales", "revenue", "income", "margin", "profit", "cashflow")):
        return "fundamental_income"
    if any(token in text for token in ("asset", "cash", "debt", "book", "equity")):
        return "fundamental_balance"
    if any(token in text for token in ("return", "price", "volume", "turnover")):
        return "price_volume"
    if any(token in text for token in ("model", "score", "forecast", "prediction")):
        return "model"
    if any(token in text for token in ("eps", "estimate", "revision", "analyst")):
        return "analyst_estimate"
    return "other"


def _balanced_parentheses(expression: str) -> bool:
    depth = 0
    for char in expression:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _to_float(value: Any) -> Optional[float]:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> Optional[int]:
    try:
        if value in (None, ""):
            return None
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _record_mutation_type(mutation_type: str):
    mapping = {
        "lookback": "mutation_lookback_changed",
        "operator": "mutation_operator_changed",
        "field": "mutation_field_changed",
        "wrapper": "mutation_wrapper_added",
    }
    stat_name = mapping.get(mutation_type)
    if stat_name:
        _increment_stat(stat_name)


def _increment_stat(name: str, amount: int = 1):
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        get_runtime_generation_stats().increment(name, amount)
    except Exception:
        return
