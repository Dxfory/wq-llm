"""Shared helpers for the Alpha Factory sidecar."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ALPHA_FACTORY_VERSION = "alpha_factory_v0.1"
REPO_ROOT = Path(__file__).resolve().parents[2]
FACTORY_ROOT = Path(__file__).resolve().parent
DATA_DIR = FACTORY_ROOT / "data"
REPORTS_DIR = FACTORY_ROOT / "reports"
CONFIG_DIR = FACTORY_ROOT / "config"

RAW_CANDIDATE_POOL_PATH = DATA_DIR / "raw_candidate_pool.jsonl"
VALIDATED_FACTOR_POOL_PATH = DATA_DIR / "validated_factor_pool.jsonl"
REJECTED_MEMORY_PATH = DATA_DIR / "rejected_memory.jsonl"
EVOLUTION_PLAN_PATH = DATA_DIR / "evolution_plan.jsonl"
SUBMIT_SHORTLIST_PATH = DATA_DIR / "submit_shortlist.csv"
SIMULATION_QUEUE_PATH = DATA_DIR / "simulation_queue.jsonl"

STATUS_REPORT_PATH = REPORTS_DIR / "alpha_factory_status.md"
VALIDATED_SUMMARY_PATH = REPORTS_DIR / "validated_pool_summary.md"
EVOLUTION_SUMMARY_PATH = REPORTS_DIR / "evolution_plan_summary.md"
SHORTLIST_REPORT_PATH = REPORTS_DIR / "submit_shortlist.md"
DISCOVERY_SUMMARY_PATH = REPORTS_DIR / "discovery_summary.md"
SIMULATION_QUEUE_SUMMARY_PATH = REPORTS_DIR / "simulation_queue_summary.md"


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def stable_hash(value: str, prefix: str = "") -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}{digest}" if prefix else digest


def normalize_expression(expression: str) -> str:
    return re.sub(r"\s+", "", (expression or "").strip())


def expression_hash(expression: str) -> str:
    return stable_hash(normalize_expression(expression), "expr_")


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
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
                value = json.loads(stripped)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if isinstance(value, dict):
                records.append(value)
            else:
                malformed += 1
    return records, malformed


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    ensure_dirs()
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ": ")) + "\n")
            count += 1
    return count


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dirs()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> int:
    ensure_dirs()
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
            count += 1
    return count


def read_csv_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return sum(1 for _ in reader)


def parse_simple_yaml(path: Path) -> dict[str, Any]:
    """Parse the small config files used by Alpha Factory.

    This intentionally supports only the simple mappings/lists used here so
    the sidecar does not need PyYAML or any new dependency.
    """

    if not path.exists():
        return {}
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    raw_lines = path.read_text(encoding="utf-8").splitlines()

    for index, raw_line in enumerate(raw_lines):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if line.startswith("- "):
            item = _parse_scalar(line[2:].strip())
            if isinstance(parent, list):
                parent.append(item)
            continue
        if ":" not in line or not isinstance(parent, dict):
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value == "":
            container = [] if _next_significant_line_is_list(raw_lines, index, indent) else {}
            parent[key] = container
            stack.append((indent, container))
        else:
            parent[key] = _parse_scalar(value)
    return root


def _parse_scalar(value: str) -> Any:
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value in {"null", "None"}:
        return None
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value.strip("\"'")


def _next_significant_line_is_list(lines: list[str], index: int, parent_indent: int) -> bool:
    for next_line in lines[index + 1 :]:
        if not next_line.strip() or next_line.lstrip().startswith("#"):
            continue
        indent = len(next_line) - len(next_line.lstrip(" "))
        if indent <= parent_indent:
            return False
        return next_line.strip().startswith("- ")
    return False


def get_metric(record: dict[str, Any], name: str) -> float | None:
    metrics = record.get("metrics")
    value = metrics.get(name) if isinstance(metrics, dict) and name in metrics else record.get(name)
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_timeout_record(record: dict[str, Any]) -> bool:
    error_message = str(record.get("error_message") or "").lower()
    status = str(record.get("simulation_status") or record.get("result_status") or "").lower()
    raw = record.get("raw_result_summary")
    error_classification = ""
    if isinstance(raw, dict):
        error_classification = str(raw.get("error_classification") or "").lower()
    final_status = str(record.get("final_status") or "").lower()
    return "timeout" in error_message or "timeout" in status or "timeout" in error_classification or "timeout" in final_status


def is_completed_record(record: dict[str, Any]) -> bool:
    if record.get("is_completed") is True:
        return True
    status = str(record.get("simulation_status") or record.get("result_status") or "").lower()
    raw = record.get("raw_result_summary")
    raw_success = isinstance(raw, dict) and raw.get("success") is True
    return status in {"simulation_succeeded", "completed", "success"} or raw_success


def clean_metric_for_timeout(record: dict[str, Any], name: str) -> float | None:
    if is_timeout_record(record):
        return None
    return get_metric(record, name)
