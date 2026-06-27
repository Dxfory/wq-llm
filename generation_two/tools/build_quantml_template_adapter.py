"""Build a sidecar adapter for QuantML high-win templates and fields.

This tool keeps the external QuantML project as reference-only. It does not
import external code, call BRAIN APIs, submit, simulate, touch databases, or
change runtime generation behavior. Outputs are planned-only memory/report
files for later research-state learning.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
CLASSIFIER_PATH = ROOT / "generation_two" / "core" / "field_family_classifier.py"
SEMANTIC_VALIDATOR_PATH = ROOT / "generation_two" / "core" / "semantic_alpha_validator.py"
DEFAULT_FIELDS_URL = (
    "https://raw.githubusercontent.com/QuantML-Research/wq-alpha-research/main/"
    "references/wq_usa_top3000_delay1_data_fields.json"
)

DEFAULTS = {
    "prototypes_out": ROOT / "generation_two" / "memory" / "quantml_template_prototypes.jsonl",
    "field_index_out": ROOT / "generation_two" / "memory" / "quantml_field_library_index.jsonl",
    "field_mapping_out": ROOT / "generation_two" / "memory" / "quantml_field_mapping_candidates.jsonl",
    "candidates_out": ROOT / "generation_two" / "memory" / "quantml_adapted_template_candidates.jsonl",
    "report_out": ROOT / "generation_two" / "reports" / "quantml_template_adapter_report.json",
    "summary_out": ROOT / "generation_two" / "reports" / "quantml_template_adapter_report.md",
}

QUANTML_HIGH_WIN_TEMPLATE_COUNT = 6

TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _load_function(path: Path, function_name: str):
    spec = importlib.util.spec_from_file_location(f"_quantml_adapter_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {function_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, function_name)


classify_field_family = _load_function(CLASSIFIER_PATH, "classify_field_family")
validate_semantic_expression = _load_function(SEMANTIC_VALIDATOR_PATH, "validate_semantic_expression")


QUANTML_TEMPLATE_PROTOTYPES: tuple[dict[str, Any], ...] = (
    {
        "source_template_id": "quantml_high_win_A",
        "name": "ROE profitability trend",
        "original_expression": "group_rank(ts_rank(operating_income / equity, 126), subindustry)",
        "template_family": "profitability_quality_trend",
        "economic_thesis": "Operating income scaled by equity can capture persistent profitability quality.",
        "required_slots": ["PROFIT_FIELD", "EQUITY_FIELD"],
        "preferred_neutralization": "SUBINDUSTRY",
        "preferred_decay": 0,
        "preferred_truncation": 0.08,
        "priority_weight": 1.0,
    },
    {
        "source_template_id": "quantml_high_win_B",
        "name": "EPS yield revision",
        "original_expression": "group_rank(ts_rank(est_eps / close, 126), industry)",
        "template_family": "analyst_eps_yield",
        "economic_thesis": "Analyst EPS expectations scaled by price can capture improving expected earnings yield.",
        "required_slots": ["ANALYST_EPS_FIELD", "PRICE_CLOSE_FIELD"],
        "preferred_neutralization": "INDUSTRY",
        "preferred_decay": 2,
        "preferred_truncation": 0.08,
        "priority_weight": 0.92,
    },
    {
        "source_template_id": "quantml_high_win_C",
        "name": "FCF yield quality",
        "original_expression": "group_rank(ts_rank(free_cash_flow_reported_value / equity, 126), industry)",
        "template_family": "cashflow_yield_quality",
        "economic_thesis": "Free-cash-flow style fields scaled by equity can capture durable cash conversion.",
        "required_slots": ["FCF_FIELD", "EQUITY_FIELD"],
        "preferred_neutralization": "INDUSTRY",
        "preferred_decay": 0,
        "preferred_truncation": 0.08,
        "priority_weight": 0.9,
    },
    {
        "source_template_id": "quantml_high_win_D",
        "name": "Profitability plus analyst mix",
        "original_expression": (
            "0.5 * group_rank(ts_rank(operating_income / equity, 126), subindustry) "
            "+ 0.5 * group_rank(ts_rank(est_eps / close, 126), industry)"
        ),
        "template_family": "profitability_analyst_mix",
        "economic_thesis": "A balanced quality and analyst signal may improve fitness while reducing single-source risk.",
        "required_slots": ["PROFIT_FIELD", "EQUITY_FIELD", "ANALYST_EPS_FIELD", "PRICE_CLOSE_FIELD"],
        "preferred_neutralization": "SUBINDUSTRY",
        "preferred_decay": 4,
        "preferred_truncation": 0.08,
        "priority_weight": 0.84,
    },
    {
        "source_template_id": "quantml_high_win_E",
        "name": "Technical reversal plus profitability",
        "original_expression": (
            "0.5 * rank(-(close / open - 1)) + 0.5 * rank(ts_rank(operating_income / equity, 126))"
        ),
        "template_family": "reversal_profitability_mix",
        "economic_thesis": "Combines short-horizon open-close reversal with a slower profitability-quality anchor.",
        "required_slots": ["PRICE_CLOSE_FIELD", "PRICE_OPEN_FIELD", "PROFIT_FIELD", "EQUITY_FIELD"],
        "preferred_neutralization": "INDUSTRY",
        "preferred_decay": 12,
        "preferred_truncation": 0.08,
        "priority_weight": 0.95,
    },
    {
        "source_template_id": "quantml_high_win_F",
        "name": "DuPont turnover times margin",
        "original_expression": "rank(ts_rank(operating_income / sales * sales / assets, 126))",
        "template_family": "dupont_profitability_decomposition",
        "economic_thesis": "Profitability and asset-turnover decomposition can identify efficient quality leaders.",
        "required_slots": ["PROFIT_FIELD", "SALES_FIELD", "ASSETS_FIELD"],
        "preferred_neutralization": "INDUSTRY",
        "preferred_decay": 4,
        "preferred_truncation": 0.08,
        "priority_weight": 0.68,
    },
)

SLOT_RULES: dict[str, tuple[str, ...]] = {
    "PROFIT_FIELD": (
        "operating_income",
        "net_income",
        "income",
        "ebitda",
        "ebit",
        "profit",
        "earnings",
        "cashflow",
    ),
    "EQUITY_FIELD": ("equity", "book_value", "shareholder_equity"),
    "ANALYST_EPS_FIELD": ("est_eps", "eps", "aeps", "eeps", "cps", "analyst"),
    "FCF_FIELD": ("free_cash_flow", "free_cash", "fcf", "cashflow", "cfps"),
    "SALES_FIELD": ("sales", "revenue"),
    "ASSETS_FIELD": ("assets", "asset"),
    "PRICE_CLOSE_FIELD": ("close",),
    "PRICE_OPEN_FIELD": ("open",),
}

PRIMITIVE_FIELDS = {
    "open": {"category": "pv", "type": "MATRIX", "coverage": 1.0, "alphaCount": 62519},
    "close": {"category": "pv", "type": "MATRIX", "coverage": 1.0, "alphaCount": 632197},
    "high": {"category": "pv", "type": "MATRIX", "coverage": 1.0, "alphaCount": 63402},
    "low": {"category": "pv", "type": "MATRIX", "coverage": 1.0, "alphaCount": 55520},
    "volume": {"category": "pv", "type": "MATRIX", "coverage": 1.0, "alphaCount": 385230},
    "vwap": {"category": "pv", "type": "MATRIX", "coverage": 1.0, "alphaCount": 75674},
    "returns": {"category": "pv", "type": "MATRIX", "coverage": 1.0, "alphaCount": 416316},
    "adv20": {"category": "pv", "type": "MATRIX", "coverage": 1.0, "alphaCount": 113533},
}


@dataclass(frozen=True)
class QuantMLAdapterOutputs:
    prototypes: list[dict[str, Any]]
    field_index: list[dict[str, Any]]
    field_mapping_candidates: list[dict[str, Any]]
    adapted_candidates: list[dict[str, Any]]
    summary: dict[str, Any]


def build_quantml_template_adapter(
    *,
    fields_path: str | Path | None = None,
    fields_url: str = DEFAULT_FIELDS_URL,
    allow_network: bool = False,
    max_fields_per_slot: int = 20,
    max_candidates_per_template: int = 10,
    seed: int | None = None,
) -> QuantMLAdapterOutputs:
    field_payload, source_status = load_external_fields(fields_path=fields_path, fields_url=fields_url, allow_network=allow_network)
    generated = generated_at(seed)
    field_index = build_field_index(field_payload, generated_at_value=generated)
    prototypes = build_template_prototypes(generated_at_value=generated)
    mapping_candidates = build_field_mapping_candidates(field_index, max_fields_per_slot=max_fields_per_slot, generated_at_value=generated)
    adapted_candidates = build_adapted_candidates(
        prototypes=prototypes,
        mapping_candidates=mapping_candidates,
        max_candidates_per_template=max_candidates_per_template,
        generated_at_value=generated,
    )
    summary = build_summary(
        source_status=source_status,
        prototypes=prototypes,
        field_index=field_index,
        mapping_candidates=mapping_candidates,
        adapted_candidates=adapted_candidates,
        seed=seed,
    )
    return QuantMLAdapterOutputs(
        prototypes=prototypes,
        field_index=field_index,
        field_mapping_candidates=mapping_candidates,
        adapted_candidates=adapted_candidates,
        summary=summary,
    )


def load_external_fields(
    *,
    fields_path: str | Path | None,
    fields_url: str,
    allow_network: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if fields_path:
        path = Path(fields_path)
        if not path.exists():
            return [], {"source": str(path), "status": "missing", "record_count": 0}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return [], {"source": str(path), "status": "malformed", "error": str(exc), "record_count": 0}
        fields = _coerce_field_list(payload)
        fields, primitive_added = _with_required_primitive_fields(fields)
        return fields, {
            "source": str(path),
            "status": "ok",
            "record_count": len(fields),
            "source_record_count": len(fields) - primitive_added,
            "primitive_field_count": primitive_added,
        }
    if allow_network:
        with urlopen(fields_url, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
        fields = _coerce_field_list(payload)
        fields, primitive_added = _with_required_primitive_fields(fields)
        return fields, {
            "source": fields_url,
            "status": "ok",
            "record_count": len(fields),
            "source_record_count": len(fields) - primitive_added,
            "primitive_field_count": primitive_added,
            "network_read": True,
        }
    return [], {
        "source": fields_url,
        "status": "network_disabled",
        "record_count": 0,
        "hint": "Pass --fields with a local JSON file or --allow-network to fetch the reference field library.",
    }


def build_template_prototypes(*, generated_at_value: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(QUANTML_TEMPLATE_PROTOTYPES, start=1):
        expression = str(item["original_expression"])
        rows.append(
            {
                **item,
                "prototype_index": index,
                "source_project": "QuantML-Research/wq-alpha-research",
                "source_kind": "external_reference",
                "template_status": "reference_prototype",
                "original_operators": extract_operators(expression),
                "original_fields": extract_fields(expression),
                "contains_group_operator": "group_rank" in expression,
                "rewrite_required_for_current_auto_path": "group_rank" in expression,
                "manual_review_required": True,
                "sidecar_only": True,
                "do_not_submit_directly": True,
                "auto_submit_allowed": False,
                "auto_simulate_allowed": False,
                "generated_at": generated_at_value,
            }
        )
    return rows


def build_field_index(field_payload: Sequence[Mapping[str, Any]], *, generated_at_value: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in field_payload:
        field_id = _text(raw.get("id")).lower()
        if not field_id or field_id in seen:
            continue
        seen.add(field_id)
        category = _category_id(raw)
        family = classify_field_family(field_id)
        alpha_count = _int(raw.get("alphaCount"))
        coverage = _float(raw.get("coverage"))
        rows.append(
            {
                "field_id": field_id,
                "description": _text(raw.get("description")),
                "category": category,
                "dataset_id": _nested_text(raw, "dataset", "id"),
                "dataset_name": _nested_text(raw, "dataset", "name"),
                "field_type": _text(raw.get("type")),
                "coverage": coverage,
                "alpha_count": alpha_count,
                "field_family": family,
                "slot_candidates": matching_slots(field_id),
                "source_project": "QuantML-Research/wq-alpha-research",
                "source_kind": "external_reference_field",
                "generated_at": generated_at_value,
            }
        )
    return sorted(rows, key=lambda row: (str(row["field_id"])))


def build_field_mapping_candidates(
    field_index: Sequence[Mapping[str, Any]],
    *,
    max_fields_per_slot: int,
    generated_at_value: str,
) -> list[dict[str, Any]]:
    by_slot: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for field in field_index:
        field_id = str(field.get("field_id") or "")
        for slot in matching_slots(field_id):
            by_slot[slot].append(_mapping_record(field, slot, generated_at_value))

    rows: list[dict[str, Any]] = []
    for slot in sorted(SLOT_RULES):
        ranked = sorted(
            by_slot.get(slot, []),
            key=lambda row: (-_float(row.get("slot_score")), str(row.get("field_id"))),
        )
        rows.extend({**row, "slot_rank": index} for index, row in enumerate(ranked[:max_fields_per_slot], start=1))
    return rows


def build_adapted_candidates(
    *,
    prototypes: Sequence[Mapping[str, Any]],
    mapping_candidates: Sequence[Mapping[str, Any]],
    max_candidates_per_template: int,
    generated_at_value: str,
) -> list[dict[str, Any]]:
    by_slot: dict[str, list[str]] = defaultdict(list)
    for row in mapping_candidates:
        slot = str(row.get("slot_name") or "")
        field = str(row.get("field_id") or "")
        if slot and field and field not in by_slot[slot]:
            by_slot[slot].append(field)

    rows: list[dict[str, Any]] = []
    for prototype in prototypes:
        missing = [slot for slot in prototype.get("required_slots", []) if not by_slot.get(slot)]
        if missing:
            continue
        combos = _slot_combinations(prototype, by_slot, max_candidates_per_template)
        for combo_index, fields in enumerate(combos, start=1):
            expression = render_adapted_expression(str(prototype["source_template_id"]), fields)
            semantic = validate_semantic_expression(expression)
            reasons = list(semantic.get("reasons") or [])
            warnings = list(semantic.get("warnings") or [])
            status = "blocked" if reasons else ("review" if warnings else "planned_only")
            if status == "blocked":
                continue
            rows.append(
                {
                    "candidate_id": f"{prototype['source_template_id']}_adapted_{combo_index:04d}",
                    "source_template_id": prototype["source_template_id"],
                    "source_project": "QuantML-Research/wq-alpha-research",
                    "original_expression": prototype["original_expression"],
                    "adapted_expression": expression,
                    "field_mapping": dict(sorted(fields.items())),
                    "template_family": prototype.get("template_family"),
                    "economic_thesis": prototype.get("economic_thesis"),
                    "preferred_neutralization": prototype.get("preferred_neutralization"),
                    "preferred_decay": prototype.get("preferred_decay"),
                    "preferred_truncation": prototype.get("preferred_truncation"),
                    "priority_weight": _float(prototype.get("priority_weight")),
                    "priority_score": _candidate_priority(prototype, fields),
                    "candidate_status": status,
                    "semantic_reasons": reasons,
                    "semantic_warnings": warnings,
                    "rewrite_notes": [
                        "group_rank removed for current auto path; use preferred_neutralization in settings instead.",
                        "Candidate is planned-only until manual or controlled simulation validates it.",
                    ],
                    "simulation_mode": "not_queued",
                    "manual_review_required": True,
                    "sidecar_only": True,
                    "do_not_submit_directly": True,
                    "auto_submit_allowed": False,
                    "auto_simulate_allowed": False,
                    "generated_at": generated_at_value,
                }
            )
    return sorted(rows, key=lambda row: (-_float(row.get("priority_score")), str(row.get("candidate_id"))))


def build_summary(
    *,
    source_status: dict[str, Any],
    prototypes: Sequence[Mapping[str, Any]],
    field_index: Sequence[Mapping[str, Any]],
    mapping_candidates: Sequence[Mapping[str, Any]],
    adapted_candidates: Sequence[Mapping[str, Any]],
    seed: int | None,
) -> dict[str, Any]:
    slot_distribution = Counter(str(row.get("slot_name")) for row in mapping_candidates)
    missing_slot_distribution: Counter[str] = Counter()
    for prototype in prototypes:
        for slot in prototype.get("required_slots", []):
            if slot_distribution.get(str(slot), 0) == 0:
                missing_slot_distribution[str(slot)] += 1

    family_distribution = Counter(str(row.get("field_family") or "unknown") for row in field_index)
    category_distribution = Counter(str(row.get("category") or "unknown") for row in field_index)
    candidate_template_distribution = Counter(str(row.get("source_template_id")) for row in adapted_candidates)
    high_priority = [row for row in adapted_candidates if _float(row.get("priority_score")) >= 75]
    return {
        "generated_at": generated_at(seed),
        "adapter_version": "quantml_template_adapter_v1",
        "source_project": "QuantML-Research/wq-alpha-research",
        "source_status": source_status,
        "prototype_count": len(prototypes),
        "external_field_count": len(field_index),
        "field_mapping_candidate_count": len(mapping_candidates),
        "adapted_candidate_count": len(adapted_candidates),
        "high_priority_candidate_count": len(high_priority),
        "field_family_distribution": _sorted_counter(family_distribution),
        "field_category_distribution": _sorted_counter(category_distribution),
        "slot_candidate_distribution": _sorted_counter(slot_distribution),
        "candidate_template_distribution": _sorted_counter(candidate_template_distribution),
        "missing_slot_distribution": _sorted_counter(missing_slot_distribution),
        "top_candidates": [_compact_candidate(row) for row in adapted_candidates[:20]],
        "learning_flow_hooks": [
            "quantml_template_prototypes.jsonl stores immutable external high-win template archetypes.",
            "quantml_field_library_index.jsonl stores the external field universe for search and slot scoring.",
            "quantml_field_mapping_candidates.jsonl lets future learning promote fields by observed results.",
            "quantml_adapted_template_candidates.jsonl is planned-only evidence for controlled manual simulation.",
        ],
        "next_step": "Manually or controlled-run a small 20-50 candidate batch, then feed results back into quality, policy, and field promotion memory.",
        "sidecar_only": True,
        "manual_review_required": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "risk_warnings": [
            "No automatic simulation or submission was performed.",
            "External templates remain reference-derived and must be validated by local results before generation integration.",
            "Full 4367-field expansion should be filtered by slot, family, coverage, alpha_count, and observed result evidence.",
            "Do not enable Step4 generation consumption until explicit feature flags and flags-off tests exist.",
        ],
    }


def render_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# QuantML Template Adapter Report",
        "",
        "## Summary",
        "",
        f"- generated_at: {summary.get('generated_at')}",
        f"- adapter_version: {summary.get('adapter_version')}",
        f"- source_project: {summary.get('source_project')}",
        f"- prototype_count: {summary.get('prototype_count', 0)}",
        f"- external_field_count: {summary.get('external_field_count', 0)}",
        f"- field_mapping_candidate_count: {summary.get('field_mapping_candidate_count', 0)}",
        f"- adapted_candidate_count: {summary.get('adapted_candidate_count', 0)}",
        f"- high_priority_candidate_count: {summary.get('high_priority_candidate_count', 0)}",
        f"- sidecar_only: {summary.get('sidecar_only')}",
        f"- auto_submit_allowed: {summary.get('auto_submit_allowed')}",
        f"- auto_simulate_allowed: {summary.get('auto_simulate_allowed')}",
        "",
        "## Slot Candidate Distribution",
        "",
    ]
    _append_distribution(lines, summary.get("slot_candidate_distribution"))
    lines.extend(["", "## Missing Slot Distribution", ""])
    _append_distribution(lines, summary.get("missing_slot_distribution"))
    lines.extend(["", "## Candidate Template Distribution", ""])
    _append_distribution(lines, summary.get("candidate_template_distribution"))
    lines.extend(["", "## Top Candidates", ""])
    top = summary.get("top_candidates") or []
    if top:
        for row in top:
            lines.append(
                f"- {row.get('candidate_id')}: score={row.get('priority_score')}, "
                f"template={row.get('source_template_id')}, expr={row.get('adapted_expression')}"
            )
    else:
        lines.append("- None.")
    lines.extend(["", "## Learning Flow Hooks", ""])
    for hook in summary.get("learning_flow_hooks") or []:
        lines.append(f"- {hook}")
    lines.extend(["", "## Warnings", ""])
    for warning in summary.get("risk_warnings") or []:
        lines.append(f"- {warning}")
    lines.append("")
    return "\n".join(lines)


def render_adapted_expression(template_id: str, fields: Mapping[str, str]) -> str:
    profit = fields.get("PROFIT_FIELD", "")
    equity = fields.get("EQUITY_FIELD", "")
    eps = fields.get("ANALYST_EPS_FIELD", "")
    fcf = fields.get("FCF_FIELD", "")
    sales = fields.get("SALES_FIELD", "")
    assets = fields.get("ASSETS_FIELD", "")
    close = fields.get("PRICE_CLOSE_FIELD", "close")
    open_ = fields.get("PRICE_OPEN_FIELD", "open")
    if template_id == "quantml_high_win_A":
        return f"rank(ts_rank({profit} / {equity}, 126))"
    if template_id == "quantml_high_win_B":
        return f"rank(ts_rank({eps} / {close}, 126))"
    if template_id == "quantml_high_win_C":
        return f"rank(ts_rank({fcf} / {equity}, 126))"
    if template_id == "quantml_high_win_D":
        return f"0.5 * rank(ts_rank({profit} / {equity}, 126)) + 0.5 * rank(ts_rank({eps} / {close}, 126))"
    if template_id == "quantml_high_win_E":
        return f"0.5 * rank(-({close} / {open_} - 1)) + 0.5 * rank(ts_rank({profit} / {equity}, 126))"
    if template_id == "quantml_high_win_F":
        return f"rank(ts_rank({profit} / {sales} * {sales} / {assets}, 126))"
    raise ValueError(f"Unknown QuantML template id: {template_id}")


def matching_slots(field_id: str) -> list[str]:
    normalized = str(field_id or "").lower()
    slots = []
    for slot, patterns in SLOT_RULES.items():
        if slot == "PRICE_CLOSE_FIELD":
            if normalized == "close":
                slots.append(slot)
            continue
        if slot == "PRICE_OPEN_FIELD":
            if normalized == "open":
                slots.append(slot)
            continue
        if slot == "EQUITY_FIELD":
            if normalized == "equity" or any(pattern in normalized for pattern in ("book_value", "shareholder_equity", "shareholders_equity")):
                slots.append(slot)
            continue
        if any(pattern in normalized for pattern in patterns):
            slots.append(slot)
    return slots


def extract_operators(expression: str) -> list[str]:
    return sorted(set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression or "")))


def extract_fields(expression: str) -> list[str]:
    operators = set(extract_operators(expression))
    non_fields = operators | {
        "industry",
        "subindustry",
        "sector",
        "market",
        "country",
        "exchange",
        "nan",
        "true",
        "false",
    }
    fields = []
    for token in TOKEN_RE.findall(expression or ""):
        lower = token.lower()
        if lower in non_fields or lower.isdigit():
            continue
        if lower not in fields:
            fields.append(lower)
    return fields


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def write_jsonl(path: str | Path, records: Sequence[Mapping[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def generated_at(seed: int | None) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _coerce_field_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return [dict(item) for item in payload["results"] if isinstance(item, dict)]
    return []


def _with_required_primitive_fields(fields: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    rows = [dict(item) for item in fields if isinstance(item, Mapping)]
    seen = {_text(item.get("id")).lower() for item in rows}
    added = 0
    for field_id in ("open", "close"):
        if field_id in seen:
            continue
        rows.append({"id": field_id, **PRIMITIVE_FIELDS[field_id]})
        seen.add(field_id)
        added += 1
    return rows, added


def _mapping_record(field: Mapping[str, Any], slot: str, generated_at_value: str) -> dict[str, Any]:
    field_id = str(field.get("field_id") or "")
    return {
        "slot_name": slot,
        "field_id": field_id,
        "field_family": field.get("field_family"),
        "category": field.get("category"),
        "field_type": field.get("field_type"),
        "coverage": _float(field.get("coverage")),
        "alpha_count": _int(field.get("alpha_count")),
        "slot_score": _slot_score(field_id, field, slot),
        "selection_status": "candidate_field",
        "source_project": field.get("source_project"),
        "sidecar_only": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "generated_at": generated_at_value,
    }


def _slot_score(field_id: str, field: Mapping[str, Any], slot: str) -> float:
    alpha = _int(field.get("alpha_count"))
    coverage = _float(field.get("coverage"))
    score = min(50.0, alpha / 10000.0) + (coverage * 30.0)
    patterns = SLOT_RULES.get(slot, ())
    if patterns and field_id == patterns[0]:
        score += 30.0
    elif patterns and any(field_id.startswith(pattern) for pattern in patterns):
        score += 15.0
    if field.get("field_type") == "MATRIX":
        score += 5.0
    return round(score, 6)


def _slot_combinations(
    prototype: Mapping[str, Any],
    by_slot: Mapping[str, Sequence[str]],
    max_candidates_per_template: int,
) -> list[dict[str, str]]:
    required = [str(slot) for slot in prototype.get("required_slots", [])]
    combinations: list[dict[str, str]] = []
    for offset in range(max_candidates_per_template):
        combo: dict[str, str] = {}
        complete = True
        for slot in required:
            values = list(by_slot.get(slot) or [])
            if not values:
                complete = False
                break
            combo[slot] = values[offset % len(values)]
        if complete and combo not in combinations:
            combinations.append(combo)
    return combinations


def _candidate_priority(prototype: Mapping[str, Any], fields: Mapping[str, str]) -> float:
    weight = _float(prototype.get("priority_weight")) or 0.5
    diversity_bonus = min(10, len(set(fields.values())) * 2)
    return round(weight * 80 + diversity_bonus, 6)


def _compact_candidate(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": row.get("candidate_id"),
        "source_template_id": row.get("source_template_id"),
        "adapted_expression": row.get("adapted_expression"),
        "priority_score": row.get("priority_score"),
        "preferred_neutralization": row.get("preferred_neutralization"),
        "candidate_status": row.get("candidate_status"),
    }


def _category_id(raw: Mapping[str, Any]) -> str:
    category = raw.get("category")
    if isinstance(category, Mapping):
        return _text(category.get("id") or category.get("name") or "unknown").lower()
    return _text(category or "unknown").lower()


def _nested_text(raw: Mapping[str, Any], outer: str, inner: str) -> str:
    value = raw.get(outer)
    if isinstance(value, Mapping):
        return _text(value.get(inner))
    return ""


def _text(value: Any) -> str:
    return str(value or "").strip()


def _float(value: Any) -> float:
    try:
        if value in (None, ""):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _int(value: Any) -> int:
    try:
        if value in (None, ""):
            return 0
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _sorted_counter(counter: Counter[str]) -> dict[str, int]:
    return {key: counter[key] for key in sorted(counter)}


def _append_distribution(lines: list[str], distribution: Any) -> None:
    if isinstance(distribution, Mapping) and distribution:
        for key in sorted(distribution):
            lines.append(f"- {key}: {distribution[key]}")
    else:
        lines.append("- None.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build QuantML high-win template sidecar adapter outputs.")
    parser.add_argument("--fields", default=None, help="Local QuantML field JSON file. Use --allow-network to fetch default source.")
    parser.add_argument("--fields-url", default=DEFAULT_FIELDS_URL)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--max-fields-per-slot", type=int, default=20)
    parser.add_argument("--max-candidates-per-template", type=int, default=10)
    parser.add_argument("--prototypes-out", default=str(DEFAULTS["prototypes_out"]))
    parser.add_argument("--field-index-out", default=str(DEFAULTS["field_index_out"]))
    parser.add_argument("--field-mapping-out", default=str(DEFAULTS["field_mapping_out"]))
    parser.add_argument("--candidates-out", default=str(DEFAULTS["candidates_out"]))
    parser.add_argument("--report-out", default=str(DEFAULTS["report_out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    outputs = build_quantml_template_adapter(
        fields_path=args.fields,
        fields_url=args.fields_url,
        allow_network=args.allow_network,
        max_fields_per_slot=args.max_fields_per_slot,
        max_candidates_per_template=args.max_candidates_per_template,
        seed=args.seed,
    )
    write_jsonl(args.prototypes_out, outputs.prototypes)
    write_jsonl(args.field_index_out, outputs.field_index)
    write_jsonl(args.field_mapping_out, outputs.field_mapping_candidates)
    write_jsonl(args.candidates_out, outputs.adapted_candidates)
    write_json(args.report_out, outputs.summary)
    write_text(args.summary_out, render_markdown(outputs.summary))
    print("QuantML template adapter written")
    print(f"Prototypes: {len(outputs.prototypes)} -> {args.prototypes_out}")
    print(f"Field index: {len(outputs.field_index)} -> {args.field_index_out}")
    print(f"Field mappings: {len(outputs.field_mapping_candidates)} -> {args.field_mapping_out}")
    print(f"Adapted candidates: {len(outputs.adapted_candidates)} -> {args.candidates_out}")
    print(f"Report: {args.report_out}")
    print(f"Summary: {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
