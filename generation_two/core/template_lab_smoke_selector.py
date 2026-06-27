"""P4.5 smoke-priority selector for Template Lab simulation queues.

This sidecar ranks local queue rows by estimated simulation cost. It does not
call APIs, access credentials, run simulations, write databases, or automate
Submit Alpha.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])")
FIELD_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
EXPENSIVE_OPERATORS = {
    "ts_corr": 45,
    "ts_covariance": 45,
    "ts_regression": 55,
    "ts_arg_max": 18,
    "ts_arg_min": 18,
    "ts_min": 14,
    "ts_max": 14,
}
WARNING_PENALTIES = {
    "decay_zero_turnover_risk": 8,
    "very_short_lookback_turnover_risk": 7,
    "exploration_mode": 6,
}
RESERVED = {
    "rank",
    "zscore",
    "abs",
    "log",
    "sqrt",
    "ts_mean",
    "ts_rank",
    "ts_zscore",
    "ts_delta",
    "ts_min",
    "ts_max",
    "ts_corr",
    "ts_covariance",
    "ts_regression",
    "ts_arg_max",
    "ts_arg_min",
    "add",
    "subtract",
    "multiply",
    "divide",
    "and",
    "or",
}


@dataclass(frozen=True)
class ExpressionComplexity:
    expression_length: int
    operator_count: int
    nesting_depth: int
    max_lookback: int
    total_lookback_sum: int
    ts_operator_count: int
    group_operator_count: int
    binary_vector_operator_count: int
    expensive_operator_penalty: float
    heavy_field_penalty: float
    complexity_score: float
    operators: list[str]
    fields: list[str]


@dataclass(frozen=True)
class SmokeCandidateScore:
    queue_id: str
    expression_complexity_score: float
    estimated_simulation_cost: float
    smoke_priority_score: float
    smoke_selector_reasons: list[str]
    smoke_selector_penalties: list[str]


def load_queue(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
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


def estimate_expression_complexity(expression: str) -> ExpressionComplexity:
    text = str(expression or "")
    operators = [operator.lower() for operator in OPERATOR_RE.findall(text)]
    lookbacks = [int(float(value)) for value in NUMBER_RE.findall(text)]
    fields = _extract_fields(text, operators)
    expensive_penalty = sum(EXPENSIVE_OPERATORS.get(operator, 0) for operator in operators)
    for operator in operators:
        if operator.startswith("vec_"):
            expensive_penalty += 25
        if operator == "ts_rank" and (lookbacks and max(lookbacks) >= 60):
            expensive_penalty += 10
    heavy_penalty = _heavy_field_penalty(fields)
    ts_count = sum(1 for operator in operators if operator.startswith("ts_"))
    group_count = sum(1 for operator in operators if operator.startswith("group_"))
    binary_vector_count = sum(1 for operator in operators if operator in {"add", "subtract", "multiply", "divide"} or operator.startswith("vec_"))
    max_lookback = max(lookbacks) if lookbacks else 0
    total_lookback = sum(lookbacks)
    depth = _nesting_depth(text)
    score = (
        len(text) * 0.12
        + len(operators) * 4
        + depth * 6
        + max_lookback * 0.18
        + total_lookback * 0.04
        + ts_count * 5
        + group_count * 12
        + binary_vector_count * 5
        + expensive_penalty
        + heavy_penalty
    )
    return ExpressionComplexity(
        expression_length=len(text),
        operator_count=len(operators),
        nesting_depth=depth,
        max_lookback=max_lookback,
        total_lookback_sum=total_lookback,
        ts_operator_count=ts_count,
        group_operator_count=group_count,
        binary_vector_operator_count=binary_vector_count,
        expensive_operator_penalty=round(expensive_penalty, 6),
        heavy_field_penalty=round(heavy_penalty, 6),
        complexity_score=round(score, 6),
        operators=operators,
        fields=fields,
    )


def estimate_simulation_cost(row: Mapping[str, Any]) -> float:
    complexity = estimate_expression_complexity(str(row.get("expression") or ""))
    warnings = row.get("warnings") if isinstance(row.get("warnings"), list) else []
    warning_penalty = sum(WARNING_PENALTIES.get(str(warning), 2) for warning in warnings)
    mode_penalty = 8 if row.get("generation_mode") == "exploration" else 0
    decay = _number(row.get("decay"))
    decay_penalty = 5 if decay == 0 else 0
    return round(complexity.complexity_score + warning_penalty + mode_penalty + decay_penalty, 6)


def compute_smoke_priority(row: Mapping[str, Any]) -> SmokeCandidateScore:
    complexity = estimate_expression_complexity(str(row.get("expression") or ""))
    cost = estimate_simulation_cost(row)
    reasons: list[str] = []
    penalties: list[str] = []
    priority = 100.0 - cost
    mode = str(row.get("generation_mode") or "")
    if mode == "exploit":
        priority += 12
        reasons.append("exploit_mode")
    elif mode == "mutation":
        priority += 5
        reasons.append("mutation_mode")
    elif mode == "exploration":
        priority -= 8
        penalties.append("exploration_mode")
    priority_score = _number(row.get("priority_score"))
    if priority_score is not None:
        priority += (priority_score - 50) * 0.35
    if complexity.max_lookback and 10 <= complexity.max_lookback <= 60:
        priority += 4
        reasons.append("moderate_lookback")
    if _number(row.get("decay")) and (_number(row.get("decay")) or 0) > 0:
        priority += 4
        reasons.append("positive_decay")
    if complexity.operator_count <= 2:
        priority += 5
        reasons.append("few_operators")
    if complexity.nesting_depth >= 4:
        priority -= 8
        penalties.append("high_nesting_depth")
    if complexity.ts_operator_count >= 3:
        priority -= 8
        penalties.append("many_ts_operators")
    if complexity.heavy_field_penalty:
        priority -= complexity.heavy_field_penalty * 0.6
        penalties.append("heavy_model_or_vendor_field")
    if complexity.expensive_operator_penalty:
        priority -= complexity.expensive_operator_penalty * 0.4
        penalties.append("expensive_operator")
    for warning in row.get("warnings") if isinstance(row.get("warnings"), list) else []:
        priority -= WARNING_PENALTIES.get(str(warning), 2)
        penalties.append(str(warning))
    if str(row.get("source_template_status") or "") in {"cooldown", "retired"}:
        priority -= 30
        penalties.append("source_template_cooldown_or_retired")
    priority += (_stable_noise(str(row.get("queue_id") or row.get("expression") or "")) - 0.5) * 0.5
    return SmokeCandidateScore(
        queue_id=str(row.get("queue_id") or ""),
        expression_complexity_score=complexity.complexity_score,
        estimated_simulation_cost=cost,
        smoke_priority_score=round(max(0.0, min(100.0, priority)), 6),
        smoke_selector_reasons=_unique(reasons),
        smoke_selector_penalties=_unique(penalties),
    )


def select_smoke_candidates(rows: Sequence[Mapping[str, Any]], max_items: int = 20, seed: int = 42) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for row in rows:
        score = compute_smoke_priority(row)
        enriched = dict(row)
        enriched.update(
            {
                "expression_complexity_score": score.expression_complexity_score,
                "estimated_simulation_cost": score.estimated_simulation_cost,
                "smoke_priority_score": score.smoke_priority_score,
                "smoke_selector_reasons": score.smoke_selector_reasons,
                "smoke_selector_penalties": score.smoke_selector_penalties,
            }
        )
        scored.append(enriched)
    scored.sort(key=lambda row: (-float(row["smoke_priority_score"]), float(row["estimated_simulation_cost"]), str(row.get("queue_id"))))
    selected = scored[: max(0, int(max_items))]
    for index, row in enumerate(selected, start=1):
        row["smoke_rank"] = index
    return selected


def split_smoke_queue(rows: Sequence[Mapping[str, Any]], chunk_size: int = 5) -> list[list[dict[str, Any]]]:
    size = max(1, int(chunk_size))
    copied = [dict(row) for row in rows]
    return [copied[index : index + size] for index in range(0, len(copied), size)]


def write_smoke_queue(
    *,
    rows: Sequence[Mapping[str, Any]],
    chunks: Sequence[Sequence[Mapping[str, Any]]],
    out_queue: str | Path,
    out_chunks_dir: str | Path,
    summary_out: str | Path,
    summary_text: str,
    dry_run: bool = False,
) -> None:
    if dry_run:
        return
    _write_jsonl_atomic(Path(out_queue), rows)
    chunk_dir = Path(out_chunks_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for old in chunk_dir.glob("template_lab_smoke_chunk_*.jsonl"):
        old.unlink()
    for index, chunk in enumerate(chunks, start=1):
        _write_jsonl_atomic(chunk_dir / f"template_lab_smoke_chunk_{index:04d}.jsonl", chunk)
    _write_text_atomic(Path(summary_out), summary_text)


def render_smoke_summary(
    *,
    input_count: int,
    selected: Sequence[Mapping[str, Any]],
    chunks: Sequence[Sequence[Mapping[str, Any]]],
    expensive_excluded: Sequence[Mapping[str, Any]],
    out_queue: str | Path,
    out_chunks_dir: str | Path,
    dry_run: bool,
) -> str:
    first_chunk = Path(out_chunks_dir) / "template_lab_smoke_chunk_0001.jsonl"
    dry_command = (
        "python -u generation_two/tools/run_controlled_simulation_queue.py "
        f"--queue {first_chunk.as_posix()} "
        "--policy generation_two/memory/template_lab_controlled_simulation_policy.json "
        "--out generation_two/memory/template_lab_simulation_results/template_lab_smoke_results_chunk_0001.jsonl "
        "--summary-out generation_two/reports/template_lab_smoke_simulation_run_summary_chunk_0001.md "
        "--max-items 1 --dry-run"
    )
    execute_command = dry_command.replace(" --dry-run", " --execute")
    warning_counts = Counter(w for row in selected for w in row.get("warnings", []) if isinstance(row.get("warnings"), list))
    lines = [
        "# Template Lab Smoke Queue Summary",
        "",
        "No WorldQuant API call was made. Submit Alpha remains manual.",
        "",
        "## Counts",
        "",
        f"- input queue rows: {input_count}",
        f"- selected smoke rows: {len(selected)}",
        f"- chunk count: {len(chunks)}",
        f"- dry_run: {dry_run}",
        "",
        "## Top Smoke Candidates",
        "",
        "| rank | queue_id | template_id | expression | estimated cost | priority | reasons | penalties |",
        "|---|---|---|---|---:|---:|---|---|",
    ]
    for row in selected[:20]:
        lines.append(
            f"| {row.get('smoke_rank')} | {row.get('queue_id')} | {row.get('template_id')} | "
            f"{_md(row.get('expression'))} | {row.get('estimated_simulation_cost')} | {row.get('smoke_priority_score')} | "
            f"{', '.join(row.get('smoke_selector_reasons') or []) or 'none'} | "
            f"{', '.join(row.get('smoke_selector_penalties') or []) or 'none'} |"
        )
    lines.extend(["", "## Expensive Excluded Examples", ""])
    if not expensive_excluded:
        lines.append("- None")
    for row in expensive_excluded[:10]:
        lines.append(
            f"- queue_id={row.get('queue_id')} cost={row.get('estimated_simulation_cost')} "
            f"priority={row.get('smoke_priority_score')} expression={row.get('expression')}"
        )
    lines.extend(["", "## Warning Distribution", ""])
    _append_counter(lines, dict(warning_counts))
    lines.extend(
        [
            "",
            "## Output Paths",
            "",
            f"- smoke queue: {Path(out_queue).as_posix()}",
            f"- smoke chunks: {Path(out_chunks_dir).as_posix()}",
            "",
            "## Recommended Smoke Env Vars",
            "",
            "- PYTHONUNBUFFERED=1",
            "- WQ_SIM_MAX_WORKERS=1",
            "- WQ_BRAIN_MAX_CONCURRENT=1",
            "- WQ_SIM_POLL_INTERVAL=10",
            "- WQ_SIM_MAX_RUNTIME_SECONDS=600",
            "- WQ_SIM_STALE_PROGRESS_SECONDS=300",
            "- WQ_HTTP_TIMEOUT_SECONDS=60",
            "- WQ_SIM_PROGRESS_WARNING_EVERY=30",
            "",
            "## Next Commands",
            "",
            "Dry-run the first smoke row:",
            "",
            f"```bash\n{dry_command}\n```",
            "",
            "Safe execute one smoke row only after human approval and credential readiness:",
            "",
            f"```bash\n{execute_command}\n```",
        ]
    )
    return "\n".join(lines) + "\n"


def expensive_excluded_examples(all_rows: Sequence[Mapping[str, Any]], selected: Sequence[Mapping[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    selected_ids = {row.get("queue_id") for row in selected}
    enriched: list[dict[str, Any]] = []
    for row in all_rows:
        if row.get("queue_id") in selected_ids:
            continue
        score = compute_smoke_priority(row)
        clone = dict(row)
        clone["estimated_simulation_cost"] = score.estimated_simulation_cost
        clone["smoke_priority_score"] = score.smoke_priority_score
        enriched.append(clone)
    enriched.sort(key=lambda row: (-float(row["estimated_simulation_cost"]), str(row.get("queue_id"))))
    return enriched[:limit]


def _extract_fields(expression: str, operators: Sequence[str]) -> list[str]:
    operator_set = set(operators) | RESERVED
    fields: list[str] = []
    for token in FIELD_RE.findall(expression):
        lower = token.lower()
        if lower in operator_set:
            continue
        if re.fullmatch(r"\d+", token):
            continue
        if "_" in token or lower.startswith(("mdl", "anl", "fnd", "pv", "vol")) or lower in {"returns", "volume", "adv20", "close"}:
            fields.append(lower)
    return _unique(fields)


def _heavy_field_penalty(fields: Sequence[str]) -> float:
    penalty = 0.0
    for field in fields:
        lower = field.lower()
        if lower.startswith("mdl"):
            penalty += 24
        if "model" in lower or "qes" in lower or "risk" in lower or "vendor" in lower:
            penalty += 12
    return penalty


def _nesting_depth(expression: str) -> int:
    depth = 0
    max_depth = 0
    for char in expression:
        if char == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif char == ")":
            depth = max(0, depth - 1)
    return max_depth


def _number(value: Any) -> float | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _stable_noise(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return int(digest, 16) / float(0xFFFFFFFFFFFF)


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            handle.write("\n")
    tmp.replace(path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except PermissionError:
        if tmp.exists():
            tmp.unlink()
        path.write_text(text, encoding="utf-8")


def _append_counter(lines: list[str], values: Mapping[str, int]) -> None:
    if not values:
        lines.append("- None")
        return
    for key, value in values.items():
        lines.append(f"- {key}: {value}")


def _md(value: Any) -> str:
    return str(value).replace("|", "/")


def _unique(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result
