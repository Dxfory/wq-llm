"""Export Alpha Factory simulation queue rows into safe runner chunks.

This sidecar only rewrites local Alpha Factory queue rows into JSONL chunks.
It does not call WorldQuant, submit alphas, write databases, or import GUI /
Step4 / Step5 / Step6 runtime modules.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import re
from pathlib import Path
from typing import Any

from generation_two.alpha_factory.common import (
    CONFIG_DIR,
    DATA_DIR,
    REJECTED_MEMORY_PATH,
    REPORTS_DIR,
    SIMULATION_QUEUE_PATH,
    normalize_expression,
    parse_simple_yaml,
    stable_hash,
)


CHUNK_DIR = DATA_DIR / "simulation_chunks"
SUMMARY_PATH = REPORTS_DIR / "simulation_chunk_summary.md"
DEFAULT_CHUNK_SIZE = 5
CHUNK_NAME_TEMPLATE = "alpha_factory_queue_chunk_{index:04d}.jsonl"

TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
PLACEHOLDER_RE = re.compile(r"(<\s*field\s*>|\{\s*field\s*\}|\b(?:OPERATOR|DATA_FIELD)[A-Za-z0-9_]*\b)")

UNARY_OPERATORS = {"abs", "log", "rank", "sqrt", "zscore"}
BINARY_OPERATORS = {"add", "and", "divide", "greater", "less", "multiply", "or", "subtract"}
ALLOWED_TS_OPERATORS = {
    "ts_arg_max",
    "ts_arg_min",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
}
DEFAULT_FORBIDDEN_OPERATORS = {
    "bucket",
    "power",
    "quantile",
    "self_corr",
    "signed_power",
    "trade_when",
    "ts_backfill",
}
DEFAULT_FORBIDDEN_PREFIXES = {"group_", "reduce_", "vec_"}
DEFAULT_UNSAFE_FIELD_MARKERS = {"event", "halted", "news", "split"}


def export_simulation_chunks(
    *,
    queue_path: str | Path = SIMULATION_QUEUE_PATH,
    chunk_dir: str | Path = CHUNK_DIR,
    summary_path: str | Path = SUMMARY_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    seed: int | None = None,
) -> dict[str, Any]:
    """Validate and export safe Alpha Factory queue rows into chunk files."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    generated_at = _generated_at(seed)
    queue_records, malformed_queue_lines = _read_jsonl(Path(queue_path))
    rejected_expressions, malformed_rejected_lines = _load_rejected_expression_keys()
    safety_config = _load_safety_config()

    exported_rows: list[dict[str, Any]] = []
    skipped_reasons: Counter[str] = Counter()
    for row in queue_records:
        reasons = _validate_source_row(row, rejected_expressions, safety_config)
        if reasons:
            for reason in reasons:
                skipped_reasons[reason] += 1
            continue
        exported_rows.append(_export_row(row))

    out_dir = Path(chunk_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _remove_stale_chunks(out_dir)
    chunk_paths = _write_chunks(out_dir, exported_rows, chunk_size)

    summary = _build_summary(
        generated_at=generated_at,
        queue_path=Path(queue_path),
        source_queue_count=len(queue_records),
        exported_queue_count=len(exported_rows),
        chunk_size=chunk_size,
        chunk_paths=chunk_paths,
        malformed_queue_lines=malformed_queue_lines,
        malformed_rejected_lines=malformed_rejected_lines,
        skipped_reasons=skipped_reasons,
        exported_rows=exported_rows,
    )
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(_render_summary(summary, exported_rows), encoding="utf-8", newline="\n")
    return summary


def _export_row(row: dict[str, Any]) -> dict[str, Any]:
    candidate_id = str(row.get("candidate_id") or row.get("source_candidate_id") or row.get("queue_id") or "")
    queue_id = str(row.get("queue_id") or stable_hash(f"alpha_factory_queue|{candidate_id}|{row.get('expression')}", "afq_"))
    exported = {
        "candidate_id": candidate_id,
        "queue_id": queue_id,
        "expression": str(row.get("expression") or "").strip(),
        "settings": row.get("settings"),
        "auto_submit_allowed": False,
        "manual_review_required_before_submit": True,
        "status": "pending_simulation",
        "simulate_only": True,
        "source": row.get("source") or "alpha_factory",
    }

    optional_keys = (
        "source_candidate_id",
        "source_alpha_id",
        "source_factor_id",
        "safe_queue_id",
        "queue_rank",
        "expression_family",
        "field",
        "field_family",
        "parameter_signature",
        "discovery_score",
    )
    for key in optional_keys:
        if key in row and row.get(key) not in (None, ""):
            exported[key] = row[key]
    return exported


def _validate_source_row(
    row: dict[str, Any],
    rejected_expressions: set[str],
    safety_config: dict[str, Any],
) -> list[str]:
    reasons: list[str] = []
    expression = str(row.get("expression") or "").strip()
    settings = row.get("settings")

    if row.get("auto_submit_allowed") is True:
        reasons.append("auto_submit_allowed_true")
    if not expression:
        reasons.append("missing_expression")
    if not isinstance(settings, dict) or not settings:
        reasons.append("missing_settings")
    if expression and normalize_expression(expression) in rejected_expressions:
        reasons.append("rejected_exact_expression")
    if expression:
        reasons.extend(_validate_expression(expression, safety_config))
    return _dedupe_ordered(reasons)


def _validate_expression(expression: str, safety_config: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    normalized = expression.lower()
    tokens = {token.lower() for token in TOKEN_RE.findall(expression)}
    forbidden_operators = set(safety_config.get("operators") or DEFAULT_FORBIDDEN_OPERATORS)
    forbidden_prefixes = tuple(safety_config.get("operator_prefixes") or DEFAULT_FORBIDDEN_PREFIXES)
    unsafe_field_markers = tuple(safety_config.get("unsafe_event_field_markers") or DEFAULT_UNSAFE_FIELD_MARKERS)

    if PLACEHOLDER_RE.search(expression):
        reasons.append("unreplaced_placeholder")
    if not _balanced_parentheses(expression):
        reasons.append("malformed_parentheses")
    for operator in forbidden_operators:
        operator_l = str(operator).lower()
        if operator_l in tokens or re.search(rf"\b{re.escape(operator_l)}\s*\(", normalized):
            reasons.append(f"forbidden_operator:{operator_l}")
    for token in tokens:
        for prefix in forbidden_prefixes:
            prefix_l = str(prefix).lower()
            if token.startswith(prefix_l):
                reasons.append(f"forbidden_operator_prefix:{prefix_l}*")
        for marker in unsafe_field_markers:
            marker_l = str(marker).lower()
            if marker_l and marker_l in token:
                reasons.append(f"unsafe_field_marker:{marker_l}")
    for operator in OPERATOR_RE.findall(expression):
        operator_l = operator.lower()
        if operator_l.startswith("ts_") and operator_l not in ALLOWED_TS_OPERATORS:
            reasons.append(f"unknown_ts_operator:{operator_l}")
    reasons.extend(_malformed_call_reasons(expression))
    return _dedupe_ordered(reasons)


def _malformed_call_reasons(expression: str) -> list[str]:
    reasons: list[str] = []
    for operator in UNARY_OPERATORS:
        for args in _call_args(expression, operator):
            if len(args) != 1:
                reasons.append(f"malformed_unary_call:{operator}")
    for operator in BINARY_OPERATORS:
        for args in _call_args(expression, operator):
            if len(args) != 2:
                reasons.append(f"malformed_binary_call:{operator}")
    return reasons


def _call_args(expression: str, operator: str) -> list[list[str]]:
    calls: list[list[str]] = []
    pattern = re.compile(rf"\b{re.escape(operator)}\s*\(", re.IGNORECASE)
    for match in pattern.finditer(expression):
        start = match.end()
        depth = 1
        current: list[str] = []
        args: list[str] = []
        for char in expression[start:]:
            if char == "(":
                depth += 1
                current.append(char)
            elif char == ")":
                depth -= 1
                if depth == 0:
                    arg = "".join(current).strip()
                    if arg:
                        args.append(arg)
                    calls.append(args)
                    break
                current.append(char)
            elif char == "," and depth == 1:
                args.append("".join(current).strip())
                current = []
            else:
                current.append(char)
    return calls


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


def _load_safety_config() -> dict[str, Any]:
    config = parse_simple_yaml(CONFIG_DIR / "blacklist.yaml")
    if not isinstance(config, dict):
        return {}
    return config


def _load_rejected_expression_keys() -> tuple[set[str], int]:
    records, malformed = _read_jsonl(REJECTED_MEMORY_PATH)
    keys: set[str] = set()
    for record in records:
        expression = str(record.get("expression") or "").strip()
        if expression:
            keys.add(normalize_expression(expression))
    return keys, malformed


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    malformed = 0
    if not path.exists():
        return records, malformed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if isinstance(payload, dict):
                records.append(payload)
            else:
                malformed += 1
    return records, malformed


def _remove_stale_chunks(chunk_dir: Path) -> None:
    for path in chunk_dir.glob("alpha_factory_queue_chunk_*.jsonl"):
        if path.is_file():
            path.unlink()


def _write_chunks(chunk_dir: Path, rows: list[dict[str, Any]], chunk_size: int) -> list[Path]:
    paths: list[Path] = []
    for index, start in enumerate(range(0, len(rows), chunk_size), start=1):
        path = chunk_dir / CHUNK_NAME_TEMPLATE.format(index=index)
        chunk = rows[start : start + chunk_size]
        path.write_text(
            "".join(json.dumps(row, sort_keys=True, separators=(",", ": ")) + "\n" for row in chunk),
            encoding="utf-8",
            newline="\n",
        )
        paths.append(path)
    return paths


def _build_summary(
    *,
    generated_at: str,
    queue_path: Path,
    source_queue_count: int,
    exported_queue_count: int,
    chunk_size: int,
    chunk_paths: list[Path],
    malformed_queue_lines: int,
    malformed_rejected_lines: int,
    skipped_reasons: Counter[str],
    exported_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "generated_at": generated_at,
        "queue_path": str(queue_path),
        "source_queue_count": source_queue_count,
        "queue_count": exported_queue_count,
        "chunk_count": len(chunk_paths),
        "chunk_size": chunk_size,
        "first_5_chunk_paths": [str(path) for path in chunk_paths[:5]],
        "top_50_n_distribution": dict(sorted(Counter(_parameter_bucket(row, "N") for row in exported_rows[:50]).items(), key=_parameter_sort_key)),
        "top_50_m_distribution": dict(sorted(Counter(_parameter_bucket(row, "M") for row in exported_rows[:50]).items(), key=_parameter_sort_key)),
        "first_15_sample_candidates": [
            {
                "candidate_id": row.get("candidate_id", ""),
                "queue_id": row.get("queue_id", ""),
                "expression": row.get("expression", ""),
            }
            for row in exported_rows[:15]
        ],
        "auto_submit_allowed": False,
        "manual_review_required_before_submit": True,
        "api_calls": 0,
        "submit_alpha_calls": 0,
        "db_writes": 0,
        "malformed_queue_lines": malformed_queue_lines,
        "malformed_rejected_lines": malformed_rejected_lines,
        "skipped_count": sum(skipped_reasons.values()),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
    }


def _render_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Alpha Factory Simulation Chunk Summary",
        "",
        f"- Generated at: {summary['generated_at']}",
        f"- Source queue: {summary['queue_path']}",
        f"- Source queue rows read: {summary['source_queue_count']}",
        f"- Queue count exported: {summary['queue_count']}",
        f"- Chunk count: {summary['chunk_count']}",
        f"- Chunk size: {summary['chunk_size']}",
        "- Auto submit allowed: false",
        "- Manual review required before submit: true",
        "- API calls: 0",
        "- Submit Alpha calls: 0",
        "- DB writes: 0",
        f"- Malformed queue lines skipped: {summary['malformed_queue_lines']}",
        f"- Malformed rejected-memory lines skipped: {summary['malformed_rejected_lines']}",
        f"- Validation skipped rows: {summary['skipped_count']}",
        "",
        "## First 5 Chunk Paths",
    ]
    lines.extend(_list_lines(summary["first_5_chunk_paths"]))
    lines.extend(["", "## Top 50 N Distribution"])
    lines.extend(_dict_lines(summary["top_50_n_distribution"]))
    lines.extend(["", "## Top 50 M Distribution"])
    lines.extend(_dict_lines(summary["top_50_m_distribution"]))
    lines.extend(["", "## Validation Skips"])
    lines.extend(_dict_lines(summary["skipped_reasons"]))
    lines.extend(["", "## First 15 Sample Expressions"])
    for row in rows[:15]:
        lines.append(f"- {row.get('candidate_id', '')} / {row.get('queue_id', '')}: {row.get('expression', '')}")
    if not rows:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


def _parameter_bucket(row: dict[str, Any], name: str) -> str:
    signature = str(row.get("parameter_signature") or "")
    prefix = f"{name}="
    for part in signature.split(";"):
        part = part.strip()
        if part.startswith(prefix):
            return part
    return f"{name}=none"


def _parameter_sort_key(item: tuple[str, Any]) -> tuple[int, object]:
    key = item[0]
    if "=" not in key:
        return (1, key)
    _, value = key.split("=", 1)
    if value == "none":
        return (1, value)
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def _dict_lines(values: dict[str, Any]) -> list[str]:
    if not values:
        return ["- none"]
    return [f"- {key}: {value}" for key, value in values.items()]


def _list_lines(values: list[str]) -> list[str]:
    if not values:
        return ["- none"]
    return [f"- {value}" for value in values]


def _dedupe_ordered(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _generated_at(seed: int | None) -> str:
    if seed is None:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seed)).isoformat()
