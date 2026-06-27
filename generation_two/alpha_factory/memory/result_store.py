"""Store imported local simulation results for Alpha Factory Phase 4."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from generation_two.alpha_factory.common import FACTORY_ROOT, REPO_ROOT, read_jsonl, utc_now, write_jsonl
from generation_two.alpha_factory.simulation.result_parser import parse_result_files


SIMULATION_RESULTS_PATH = FACTORY_ROOT / "data" / "simulation_results.jsonl"
SIMULATION_RESULTS_SUMMARY_PATH = FACTORY_ROOT / "reports" / "simulation_results_summary.md"
DEFAULT_RESULT_INPUTS = [
    Path("generation_two/memory/batch_simulation_results/batch_simulation_results_chunk_*.jsonl"),
    Path("generation_two/memory/batch_simulation_results_chunk_*.jsonl"),
    Path("generation_two/memory/controlled_simulation_results_selected.jsonl"),
    Path("generation_two/memory/controlled_simulation_results_retry_once.jsonl"),
    Path("generation_two/alpha_factory/data/manual_results.csv"),
]


def import_simulation_results(
    input_paths: list[Path] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    generated_at = generated_at or utc_now()
    input_paths = default_result_input_paths() if input_paths is None else input_paths
    existing, malformed_existing = read_jsonl(SIMULATION_RESULTS_PATH)
    imported, input_status = parse_result_files(input_paths, generated_at) if input_paths else ([], [])

    merged: dict[str, dict[str, Any]] = {}
    for row in existing + imported:
        result_id = str(row.get("result_id") or "")
        if not result_id:
            continue
        current = merged.get(result_id)
        if current is None or str(row.get("imported_at") or "") >= str(current.get("imported_at") or ""):
            row["auto_submit_allowed"] = False
            row["submit_ready"] = False
            row["submitted_alpha"] = False
            merged[result_id] = row

    rows = sorted(merged.values(), key=lambda item: (str(item.get("imported_at") or ""), str(item.get("result_id") or "")))
    written = write_jsonl(SIMULATION_RESULTS_PATH, rows)
    summary = _build_summary(generated_at, input_status, imported, written, malformed_existing, rows)
    _write_summary(summary, rows)
    return summary


def _build_summary(
    generated_at: str,
    input_status: list[dict[str, Any]],
    imported: list[dict[str, Any]],
    written: int,
    malformed_existing: int,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    status_counts = Counter(str(row.get("simulation_status") or "unknown") for row in rows)
    classification_counts = Counter(str(row.get("factor_classification") or "unknown") for row in rows)
    source_file_counts = Counter(str(row.get("source_file") or "unknown") for row in rows)
    source_status_counts = Counter(
        f"{row.get('source_file') or 'unknown'} | {row.get('simulation_status') or 'unknown'}"
        for row in rows
    )
    return {
        "generated_at": generated_at,
        "input_files": input_status,
        "new_result_records": len(imported),
        "stored_result_records": written,
        "malformed_existing_lines": malformed_existing,
        "status_distribution": dict(sorted(status_counts.items())),
        "classification_distribution": dict(sorted(classification_counts.items())),
        "source_file_distribution": dict(sorted(source_file_counts.items())),
        "source_file_status_distribution": dict(sorted(source_status_counts.items())),
        "completed_results": status_counts.get("completed", 0),
        "timeout_retry_results": classification_counts.get("timeout_retry", 0),
        "timeout_final_results": classification_counts.get("timeout_final", 0),
        "failed_results": status_counts.get("failed", 0),
        "auto_submit_allowed": False,
        "submit_ready": False,
        "worldquant_api_called": False,
        "submit_alpha_called": False,
        "database_modified": False,
    }


def _write_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    SIMULATION_RESULTS_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Simulation Results Summary",
        "",
        f"- Generated at: {summary['generated_at']}",
        f"- New result records: {summary['new_result_records']}",
        f"- Stored result records: {summary['stored_result_records']}",
        f"- Malformed existing result lines: {summary['malformed_existing_lines']}",
        "- Auto submit allowed: false",
        "- Submit ready: false",
        "- WorldQuant API called: false",
        "- Submit Alpha called: false",
        "- Database modified: false",
        "",
        "## Input Files",
    ]
    if summary["input_files"]:
        for item in summary["input_files"]:
            lines.append(
                f"- {item['path']}: {item['status']} "
                f"({item['record_count']} records, {item['malformed_records']} malformed)"
            )
    else:
        lines.append("- none")
    lines.extend(["", "## Status Distribution"])
    lines.extend(_dict_lines(summary["status_distribution"]))
    lines.extend(["", "## Classification Distribution"])
    lines.extend(_dict_lines(summary["classification_distribution"]))
    lines.extend(["", "## Source File Distribution"])
    lines.extend(_dict_lines(summary["source_file_distribution"]))
    lines.extend(["", "## Source File Status Distribution"])
    lines.extend(_dict_lines(summary["source_file_status_distribution"]))
    lines.extend(["", "## Recent Results"])
    for row in rows[-10:]:
        lines.append(
            "- "
            f"{row.get('result_id')}: status={row.get('simulation_status')}, "
            f"classification={row.get('factor_classification')}, "
            f"sharpe={row.get('sharpe')}, fitness={row.get('fitness')}, "
            f"turnover={row.get('turnover')}"
        )
    if not rows:
        lines.append("- none")
    SIMULATION_RESULTS_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dict_lines(values: dict[str, Any]) -> list[str]:
    if not values:
        return ["- none"]
    return [f"- {key}: {value}" for key, value in values.items()]


def default_result_input_paths(repo_root: Path = REPO_ROOT) -> list[Path]:
    paths: list[Path] = []
    canonical_pattern = repo_root / "generation_two/memory/batch_simulation_results/batch_simulation_results_chunk_*.jsonl"
    legacy_pattern = repo_root / "generation_two/memory/batch_simulation_results_chunk_*.jsonl"
    canonical_batch_files = sorted(canonical_pattern.parent.glob(canonical_pattern.name))
    legacy_batch_files = [] if canonical_batch_files else sorted(legacy_pattern.parent.glob(legacy_pattern.name))
    paths.extend(canonical_batch_files)
    paths.extend(legacy_batch_files)

    for pattern in DEFAULT_RESULT_INPUTS[2:]:
        absolute_pattern = repo_root / pattern
        if "*" in str(pattern):
            paths.extend(sorted(absolute_pattern.parent.glob(absolute_pattern.name)))
        elif absolute_pattern.exists():
            paths.append(absolute_pattern)
    return paths
