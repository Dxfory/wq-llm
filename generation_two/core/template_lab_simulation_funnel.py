"""P4 Template Lab simulation funnel.

This sidecar turns Template Lab candidates into simulation queue/chunk files.
It is offline-only and does not call APIs, touch credentials, write databases,
load GUI/runtime generation, or automate Submit Alpha.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from .alpha_hashing import candidate_hash, expression_hash, normalize_expression, settings_hash
except ImportError:  # pragma: no cover - supports direct CLI path imports
    from alpha_hashing import candidate_hash, expression_hash, normalize_expression, settings_hash


SCHEMA_VERSION = "2.0"

PLACEHOLDER_RE = re.compile(r"\b(?:FIELD|FIELD_A|FIELD_B|LOOKBACK|SHORT_LOOKBACK|LONG_LOOKBACK|GROUP)\b")
VALID_GENERATION_MODES = {"exploit", "mutation", "exploration"}
SHORT_LOOKBACK_RE = re.compile(r"(?<![A-Za-z0-9_])(?:1|2|3)(?![A-Za-z0-9_])")


@dataclass(frozen=True)
class TemplateLabQueueRecord:
    queue_id: str
    candidate_id: str
    template_id: str
    template_signature: str
    expression: str
    region: str
    universe: str
    delay: int
    neutralization: str
    decay: int
    truncation: float
    pasteurization: str
    unit_handling: str
    nan_handling: str
    language: str
    generation_mode: str
    economic_theme: str
    economic_rationale: str
    field_family: str
    operator_family: list[str]
    source_template_score: float | None
    source_template_status: str | None
    source_confidence_score: float | None
    priority_score: float
    created_at_utc: str
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "queue_id": self.queue_id,
            "candidate_id": self.candidate_id,
            "template_id": self.template_id,
            "template_signature": self.template_signature,
            "expression": self.expression,
            "region": self.region,
            "universe": self.universe,
            "delay": self.delay,
            "neutralization": self.neutralization,
            "decay": self.decay,
            "truncation": self.truncation,
            "pasteurization": self.pasteurization,
            "unit_handling": self.unit_handling,
            "nan_handling": self.nan_handling,
            "language": self.language,
            "settings": {
                "region": self.region,
                "universe": self.universe,
                "delay": self.delay,
                "instrument_type": "Equity",
                "language": "Fast Expression",
                "neutralization": self.neutralization,
                "decay": self.decay,
                "pasteurization": self.pasteurization,
                "truncation": self.truncation,
                "unit_handling": self.unit_handling,
                "nan_handling": self.nan_handling,
            },
            "generation_mode": self.generation_mode,
            "economic_theme": self.economic_theme,
            "economic_rationale": self.economic_rationale,
            "field_family": self.field_family,
            "operator_family": list(self.operator_family),
            "source_template_score": self.source_template_score,
            "source_template_status": self.source_template_status,
            "source_confidence_score": self.source_confidence_score,
            "priority_score": self.priority_score,
            "created_at_utc": self.created_at_utc,
            "warnings": list(self.warnings),
            "auto_simulate_allowed": True,
            "auto_submit_allowed": False,
            "submit_alpha_allowed": False,
            "submitted_alpha": False,
            "manual_review_required_before_submit": True,
            "simulation_mode": "simulate_only",
            "status": "pending_simulation",
            "queue_reason": "Template Lab sidecar simulation queue; Submit Alpha disabled",
        }


@dataclass(frozen=True)
class TemplateLabFunnelReport:
    total_candidates_read: int
    accepted_count: int
    rejected_count: int
    warning_count: int
    dedup_skipped_count: int
    chunk_count: int
    generation_mode_distribution: dict[str, int]
    economic_theme_distribution: dict[str, int]
    top_warning_reasons: dict[str, int]
    top_rejection_reasons: dict[str, int]
    top_templates_by_accepted: dict[str, int]


def load_template_lab_candidates(path: str | Path, *, max_items: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source = Path(path)
    if not source.exists():
        return rows
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            if max_items is not None and len(rows) >= max_items:
                break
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


def classify_candidate_issue(candidate: Mapping[str, Any], *, strict_placeholders: bool = True) -> tuple[str, list[str]]:
    expression = _text(candidate.get("expression"))
    reasons: list[str] = []
    if not expression:
        reasons.append("missing_expression")
    if strict_placeholders and expression and PLACEHOLDER_RE.search(expression):
        reasons.append("unresolved_placeholder")
    if not _text(candidate.get("template_id")):
        reasons.append("missing_template_id")
    if not _text(candidate.get("candidate_id")):
        reasons.append("missing_candidate_id")
    for key in ("region", "universe", "delay", "neutralization", "decay", "truncation"):
        if candidate.get(key) in (None, ""):
            reasons.append(f"missing_{key}")
    if expression and not _balanced_parentheses(expression):
        reasons.append("unbalanced_parentheses")
    mode = _text(candidate.get("generation_mode"))
    if mode not in VALID_GENERATION_MODES:
        reasons.append("invalid_generation_mode")
    if reasons:
        return "rejected", reasons

    warnings = candidate_warnings(candidate)
    if warnings:
        return "warning", warnings
    return "accepted", []


def validate_candidate_for_simulation(
    candidate: Mapping[str, Any],
    *,
    seen_dedup: set[str] | None = None,
    strict_placeholders: bool = True,
    allow_warnings: bool = True,
) -> dict[str, Any]:
    status, reasons = classify_candidate_issue(candidate, strict_placeholders=strict_placeholders)
    dedup_key = simulation_dedup_key(candidate)
    if seen_dedup is not None and dedup_key in seen_dedup:
        status = "rejected"
        reasons = ["duplicate_expression_settings"]
    accepted = status in {"accepted", "warning"} and (allow_warnings or status == "accepted")
    return {
        "classification": status,
        "accepted": accepted,
        "reasons": reasons,
        "dedup_key": dedup_key,
    }


def build_template_lab_simulation_queue(
    candidates: Sequence[Mapping[str, Any]],
    *,
    strict_placeholders: bool = True,
    allow_warnings: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    seen: set[str] = set()
    dedup_skipped = 0
    for candidate in candidates:
        validation = validate_candidate_for_simulation(
            candidate,
            seen_dedup=seen,
            strict_placeholders=strict_placeholders,
            allow_warnings=allow_warnings,
        )
        if validation["classification"] == "rejected":
            rejected.append({"candidate_id": candidate.get("candidate_id"), "reasons": validation["reasons"]})
            if "duplicate_expression_settings" in validation["reasons"]:
                dedup_skipped += 1
            continue
        if validation["classification"] == "warning":
            warnings.append({"candidate_id": candidate.get("candidate_id"), "reasons": validation["reasons"]})
        if not validation["accepted"]:
            rejected.append({"candidate_id": candidate.get("candidate_id"), "reasons": validation["reasons"]})
            continue
        seen.add(validation["dedup_key"])
        queue_record = _queue_record(candidate, len(accepted) + 1, validation["reasons"], seed)
        accepted.append(queue_record.to_dict())
    accepted = sorted(accepted, key=lambda row: (-float(row["priority_score"]), row["queue_id"]))
    for index, row in enumerate(accepted, start=1):
        row["queue_id"] = f"template_lab_queue_{index:06d}"
    report = _report(candidates, accepted, rejected, warnings, dedup_skipped, chunk_count=0)
    return {"queue": accepted, "rejected": rejected, "warnings": warnings, "report": report}


def split_template_lab_simulation_queue(queue: Sequence[Mapping[str, Any]], *, chunk_size: int = 5) -> list[list[dict[str, Any]]]:
    size = max(1, int(chunk_size))
    rows = [dict(row) for row in queue]
    return [rows[index : index + size] for index in range(0, len(rows), size)]


def write_template_lab_funnel_outputs(
    *,
    queue: Sequence[Mapping[str, Any]],
    chunks: Sequence[Sequence[Mapping[str, Any]]],
    queue_path: str | Path,
    chunks_dir: str | Path,
    summary_path: str | Path,
    summary_text: str,
    dry_run: bool = False,
) -> None:
    if dry_run:
        return
    _write_jsonl_atomic(Path(queue_path), queue)
    chunk_root = Path(chunks_dir)
    chunk_root.mkdir(parents=True, exist_ok=True)
    for old_chunk in chunk_root.glob("template_lab_queue_chunk_*.jsonl"):
        old_chunk.unlink()
    for index, chunk in enumerate(chunks, start=1):
        _write_jsonl_atomic(chunk_root / f"template_lab_queue_chunk_{index:04d}.jsonl", chunk)
    _write_text_atomic(Path(summary_path), summary_text)


def render_funnel_summary(
    report: TemplateLabFunnelReport,
    *,
    queue_path: str | Path,
    chunks_dir: str | Path,
    summary_path: str | Path,
    dry_run: bool,
    chunk_size: int,
) -> str:
    first_chunk = Path(chunks_dir) / "template_lab_queue_chunk_0001.jsonl"
    dry_run_out = Path("generation_two/memory/template_lab_simulation_results/template_lab_results_chunk_0001.jsonl")
    dry_run_summary = Path("generation_two/reports/template_lab_simulation_run_summary_chunk_0001.md")
    dry_command = (
        "python generation_two/tools/run_controlled_simulation_queue.py "
        f"--queue {first_chunk.as_posix()} "
        "--policy generation_two/memory/template_lab_controlled_simulation_policy.json "
        f"--out {dry_run_out.as_posix()} "
        f"--summary-out {dry_run_summary.as_posix()} "
        f"--max-items {chunk_size} --dry-run"
    )
    execute_command = dry_command.replace(" --dry-run", " --execute")
    lines = [
        "# Template Lab Simulation Funnel Summary",
        "",
        "No WorldQuant API call was made by this funnel. Submit Alpha remains manual.",
        "",
        "## Counts",
        "",
        f"- total candidates read: {report.total_candidates_read}",
        f"- accepted count: {report.accepted_count}",
        f"- rejected count: {report.rejected_count}",
        f"- warning count: {report.warning_count}",
        f"- dedup skipped count: {report.dedup_skipped_count}",
        f"- chunk count: {report.chunk_count}",
        f"- dry_run: {dry_run}",
        f"- chunk_size: {chunk_size}",
        "",
        "## Generation Mode Distribution",
        "",
    ]
    _append_counter(lines, report.generation_mode_distribution)
    lines.extend(["", "## Economic Theme Distribution", ""])
    _append_counter(lines, report.economic_theme_distribution)
    lines.extend(["", "## Top Warning Reasons", ""])
    _append_counter(lines, report.top_warning_reasons)
    lines.extend(["", "## Top Rejection Reasons", ""])
    _append_counter(lines, report.top_rejection_reasons)
    lines.extend(["", "## Top Templates By Accepted Candidates", ""])
    _append_counter(lines, report.top_templates_by_accepted)
    lines.extend(
        [
            "",
            "## Output Paths",
            "",
            f"- queue: {Path(queue_path).as_posix()}",
            f"- chunks_dir: {Path(chunks_dir).as_posix()}",
            f"- summary: {Path(summary_path).as_posix()}",
            "",
            "## Next Commands",
            "",
            "Dry-run one chunk:",
            "",
            f"```bash\n{dry_command}\n```",
            "",
            "Safe execute one chunk only after human approval and credential readiness:",
            "",
            f"```bash\n{execute_command}\n```",
            "",
            "## Safety Notes",
            "",
            "- This funnel wrote queue/chunk sidecar files only.",
            "- It did not call WorldQuant APIs or run simulations.",
            "- It did not access credentials.",
            "- It did not modify DB, GUI, Step4, Step5, Step6, storage, schema, or alpha_factory runtime behavior.",
            "- Submit Alpha remains manual and disabled.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_policy(max_batch_size: int = 10) -> dict[str, Any]:
    return {
        "policy_version": "template_lab_simulation_funnel_v1",
        "policy_status": "controlled_simulation",
        "generated_at": "1970-01-01T00:00:00+00:00",
        "auto_simulate_allowed": True,
        "auto_submit_allowed": False,
        "manual_review_required_before_submit": True,
        "max_batch_size": min(max(1, int(max_batch_size)), 10),
        "max_concurrent_simulations": 2,
        "max_daily_simulations": 20,
        "cooldown_seconds_between_runs": 20,
        "stop_on_error_count": 3,
        "stop_on_invalid_field": True,
        "stop_on_rate_limit": True,
        "safety_guards": {
            "no_alpha_submission": True,
            "no_auto_submit": True,
            "no_credential_changes": True,
            "no_database_writes": True,
            "no_runtime_generation_integration": True,
        },
        "risk_warnings": [
            "Template Lab simulation policy is sidecar-only.",
            "Submit Alpha remains disabled and manual.",
            "Use dry-run before any explicit execute command.",
        ],
    }


def candidate_warnings(candidate: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    expression = _text(candidate.get("expression"))
    if len(expression) > 180:
        warnings.append("expression_very_long")
    truncation = _number(candidate.get("truncation"))
    if truncation is not None and truncation > 0.10:
        warnings.append("truncation_unusually_high")
    decay = _number(candidate.get("decay"))
    if decay is not None and decay > 20:
        warnings.append("decay_unusually_high")
    if decay is not None and decay == 0:
        warnings.append("decay_zero_turnover_risk")
    if SHORT_LOOKBACK_RE.search(expression):
        warnings.append("very_short_lookback_turnover_risk")
    if _text(candidate.get("source_template_status")) == "insufficient_evidence":
        warnings.append("source_template_insufficient_evidence")
    if _text(candidate.get("generation_mode")) == "exploration":
        warnings.append("exploration_mode")
    return _unique(warnings)


def simulation_dedup_key(candidate: Mapping[str, Any]) -> str:
    expression = normalize_expression(candidate.get("expression"))
    settings = _settings(candidate)
    return candidate_hash(expression_hash(expression), settings_hash(settings))


def _queue_record(candidate: Mapping[str, Any], sequence: int, warnings: Sequence[str], seed: int) -> TemplateLabQueueRecord:
    return TemplateLabQueueRecord(
        queue_id=f"template_lab_queue_{sequence:06d}",
        candidate_id=_text(candidate.get("candidate_id")),
        template_id=_text(candidate.get("template_id")),
        template_signature=_text(candidate.get("template_signature")),
        expression=_text(candidate.get("expression")),
        region=_text(candidate.get("region")) or "USA",
        universe=_text(candidate.get("universe")) or "TOP3000",
        delay=int(candidate.get("delay", 1)),
        neutralization=_text(candidate.get("neutralization")) or "SECTOR",
        decay=int(candidate.get("decay", 0)),
        truncation=float(candidate.get("truncation", 0.08)),
        pasteurization="On",
        unit_handling="Verify",
        nan_handling="Off",
        language="Fast Expression",
        generation_mode=_text(candidate.get("generation_mode")),
        economic_theme=_text(candidate.get("economic_theme")),
        economic_rationale=_text(candidate.get("economic_rationale")),
        field_family=_text(candidate.get("field_family")),
        operator_family=[str(item) for item in candidate.get("operator_family", [])] if isinstance(candidate.get("operator_family"), list) else [],
        source_template_score=_number(candidate.get("source_template_score")),
        source_template_status=_text(candidate.get("source_template_status")) or None,
        source_confidence_score=_number(candidate.get("source_confidence_score")),
        priority_score=compute_priority_score(candidate, warnings),
        created_at_utc=_text(candidate.get("created_at_utc")) or _created_at_for_seed(seed),
        warnings=list(warnings),
    )


def compute_priority_score(candidate: Mapping[str, Any], warnings: Sequence[str] | None = None) -> float:
    score = _number(candidate.get("source_template_score"))
    priority = 50.0 if score is None else score
    confidence = _number(candidate.get("source_confidence_score")) or 0.0
    priority += confidence * 10
    mode = _text(candidate.get("generation_mode"))
    if mode == "exploit":
        priority += 6
    elif mode == "mutation":
        priority += 3
    elif mode == "exploration":
        priority -= 3
    if _text(candidate.get("source_template_status")) == "insufficient_evidence":
        priority -= 1
    warning_penalty = min(len(list(warnings or [])) * 1.5, 9.0)
    priority -= warning_penalty
    priority += (_stable_unit_interval(_text(candidate.get("dedup_key")) or simulation_dedup_key(candidate)) - 0.5) * 2
    return round(max(0.0, min(100.0, priority)), 6)


def _report(
    candidates: Sequence[Mapping[str, Any]],
    accepted: Sequence[Mapping[str, Any]],
    rejected: Sequence[Mapping[str, Any]],
    warnings: Sequence[Mapping[str, Any]],
    dedup_skipped: int,
    *,
    chunk_count: int,
) -> TemplateLabFunnelReport:
    warning_reasons: list[str] = []
    for row in warnings:
        warning_reasons.extend(row.get("reasons") or [])
    rejection_reasons: list[str] = []
    for row in rejected:
        rejection_reasons.extend(row.get("reasons") or [])
    return TemplateLabFunnelReport(
        total_candidates_read=len(candidates),
        accepted_count=len(accepted),
        rejected_count=len(rejected),
        warning_count=len(warnings),
        dedup_skipped_count=dedup_skipped,
        chunk_count=chunk_count,
        generation_mode_distribution=dict(sorted(Counter(row.get("generation_mode") for row in accepted).items())),
        economic_theme_distribution=dict(sorted(Counter(row.get("economic_theme") for row in accepted).items())),
        top_warning_reasons=dict(Counter(warning_reasons).most_common(10)),
        top_rejection_reasons=dict(Counter(rejection_reasons).most_common(10)),
        top_templates_by_accepted=dict(Counter(row.get("template_id") for row in accepted).most_common(10)),
    )


def finalize_report(report: TemplateLabFunnelReport, *, chunk_count: int) -> TemplateLabFunnelReport:
    return TemplateLabFunnelReport(
        total_candidates_read=report.total_candidates_read,
        accepted_count=report.accepted_count,
        rejected_count=report.rejected_count,
        warning_count=report.warning_count,
        dedup_skipped_count=report.dedup_skipped_count,
        chunk_count=chunk_count,
        generation_mode_distribution=report.generation_mode_distribution,
        economic_theme_distribution=report.economic_theme_distribution,
        top_warning_reasons=report.top_warning_reasons,
        top_rejection_reasons=report.top_rejection_reasons,
        top_templates_by_accepted=report.top_templates_by_accepted,
    )


def _settings(candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "region": candidate.get("region"),
        "universe": candidate.get("universe"),
        "delay": candidate.get("delay"),
        "neutralization": candidate.get("neutralization"),
        "decay": candidate.get("decay"),
        "truncation": candidate.get("truncation"),
        "pasteurization": "ON",
        "nanHandling": "OFF",
        "unitHandling": "VERIFY",
        "language": "FASTEXPR",
        "instrumentType": "EQUITY",
    }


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


def _write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            handle.write("\n")
    tmp.replace(path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _append_counter(lines: list[str], values: Mapping[str, int]) -> None:
    if not values:
        lines.append("- None")
        return
    for key, value in values.items():
        lines.append(f"- {key}: {value}")


def _stable_unit_interval(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return int(digest, 16) / float(0xFFFFFFFFFFFF)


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


def _unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _created_at_for_seed(seed: int) -> str:
    return f"1970-01-01T00:00:{seed % 60:02d}Z"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
