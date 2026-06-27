"""Import existing local evidence into Alpha Factory sidecar memory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from generation_two.alpha_factory.common import (
    ALPHA_FACTORY_VERSION,
    RAW_CANDIDATE_POOL_PATH,
    REJECTED_MEMORY_PATH,
    STATUS_REPORT_PATH,
    clean_metric_for_timeout,
    ensure_dirs,
    expression_hash,
    is_completed_record,
    is_timeout_record,
    normalize_expression,
    read_jsonl,
    utc_now,
    write_jsonl,
)
from generation_two.alpha_factory.memory.reject_memory import build_reject_record, reject_key
from generation_two.alpha_factory.validation.expression_validator import validate_expression


INPUT_FILES = [
    Path("generation_two/memory/final_controlled_seed_quality_evidence.json"),
    Path("generation_two/memory/seed_quality_results_from_controlled.jsonl"),
    Path("generation_two/memory/controlled_simulation_results_selected.jsonl"),
    Path("generation_two/memory/controlled_simulation_results_retry_once.jsonl"),
    Path("generation_two/memory/batch_simulation_results_chunk_0001.jsonl"),
    Path("generation_two/memory/batch_simulation_results/batch_simulation_results_chunk_0001.jsonl"),
]

MANUAL_PROMISING_RECORD = {
    "field": "anl10_cpsnormal_increase_fy1",
    "expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1, 50))",
    "status": "promising_high_turnover",
    "sharpe": 1.01,
    "fitness": 0.26,
    "returns": 0.109,
    "turnover": 1.66,
    "drawdown": 0.18,
    "notes": "manually tested; promising but high turnover and weak investability constrained",
}

KNOWN_REJECT = {
    "expression": "ts_rank(mdl140_qes_sinc_comp, 20)",
    "reason": "completed worse, Sharpe -0.33, Fitness -0.06",
}

KNOWN_TIMEOUT_FINAL_IDS = {
    "seed_quality_safe_queue_0005",
    "seed_quality_safe_queue_0013",
    "seed_quality_safe_queue_0017",
}


def import_existing_results(repo_root: Path | None = None, generated_at: str | None = None) -> dict[str, Any]:
    repo_root = repo_root or Path.cwd()
    generated_at = generated_at or utc_now()
    ensure_dirs()

    raw_records: dict[str, dict[str, Any]] = {}
    reject_records: dict[str, dict[str, Any]] = {}
    input_status: list[dict[str, Any]] = []

    for relative_path in INPUT_FILES:
        path = repo_root / relative_path
        if not path.exists():
            input_status.append({"path": str(relative_path), "status": "missing", "record_count": 0, "malformed_lines": 0})
            continue
        if path.suffix == ".jsonl":
            records, malformed = read_jsonl(path)
            input_status.append(
                {"path": str(relative_path), "status": "ok", "record_count": len(records), "malformed_lines": malformed}
            )
        else:
            records, malformed = _read_evidence_json(path)
            input_status.append(
                {"path": str(relative_path), "status": "ok", "record_count": len(records), "malformed_lines": malformed}
            )
        for record in records:
            _ingest_record(record, str(relative_path), generated_at, raw_records, reject_records)

    manual_raw = _raw_candidate_from_record(
        {
            **MANUAL_PROMISING_RECORD,
            "alpha_id": "",
            "simulation_status": "manual_known_result",
            "source": "manual_known_result",
        },
        "manual_known_result",
        generated_at,
    )
    manual_raw["status"] = "promising_high_turnover"
    manual_raw["research_value"] = "validated_manual_promising"
    raw_records[manual_raw["candidate_id"]] = manual_raw

    known_reject_record = {
        "expression": KNOWN_REJECT["expression"],
        "alpha_id": "",
        "queue_id": "",
        "safe_queue_id": "",
    }
    reject_records[reject_key(known_reject_record)] = build_reject_record(
        known_reject_record,
        KNOWN_REJECT["reason"],
        "negative_sharpe",
        "manual_known_reject",
        generated_at,
    )

    raw_count = write_jsonl(RAW_CANDIDATE_POOL_PATH, sorted(raw_records.values(), key=lambda item: item["candidate_id"]))
    reject_count = write_jsonl(REJECTED_MEMORY_PATH, sorted(reject_records.values(), key=lambda item: item["reject_id"]))
    status = {
        "version": ALPHA_FACTORY_VERSION,
        "generated_at": generated_at,
        "input_files": input_status,
        "raw_candidate_count": raw_count,
        "rejected_memory_count": reject_count,
        "auto_submit_allowed": False,
        "worldquant_api_called": False,
        "submit_alpha_called": False,
        "database_modified": False,
    }
    _write_status_report(status)
    return status


def _read_evidence_json(path: Path) -> tuple[list[dict[str, Any]], int]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return [], 1
    records: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        for key in ("safe_queue_evidence", "reject_list", "timeout_final_list"):
            values = payload.get(key)
            if isinstance(values, list):
                records.extend(item for item in values if isinstance(item, dict))
    return records, 0


def _ingest_record(
    record: dict[str, Any],
    source: str,
    generated_at: str,
    raw_records: dict[str, dict[str, Any]],
    reject_records: dict[str, dict[str, Any]],
) -> None:
    expression = str(record.get("expression") or "")
    if expression:
        raw = _raw_candidate_from_record(record, source, generated_at)
        raw_records[raw["candidate_id"]] = raw

    safe_queue_id = str(record.get("safe_queue_id") or "")
    sharpe = clean_metric_for_timeout(record, "sharpe")
    fitness = clean_metric_for_timeout(record, "fitness")
    final_status = str(record.get("final_status") or "").lower()
    if safe_queue_id in KNOWN_TIMEOUT_FINAL_IDS or "failed_timeout_final" in final_status:
        reject_records[reject_key(record)] = build_reject_record(
            record, "timeout_after_retry_once", "timeout_final", source, generated_at
        )
        return
    if is_timeout_record(record):
        return
    if is_completed_record(record) and (sharpe is not None and sharpe < 0 or fitness is not None and fitness < 0):
        reject_records[reject_key(record)] = build_reject_record(
            record, "negative_sharpe_or_fitness", "negative_sharpe", source, generated_at
        )


def _raw_candidate_from_record(record: dict[str, Any], source: str, generated_at: str) -> dict[str, Any]:
    expression = str(record.get("expression") or "")
    validation = validate_expression(expression)
    is_timeout = is_timeout_record(record)
    candidate_id = record.get("candidate_id") or expression_hash(expression)
    return {
        "candidate_id": candidate_id,
        "created_at": generated_at,
        "source": source,
        "alpha_id": record.get("alpha_id") or "",
        "queue_id": record.get("queue_id") or "",
        "safe_queue_id": record.get("safe_queue_id") or "",
        "field": record.get("field") or (validation.fields[0] if validation.fields else ""),
        "field_family": record.get("field_family") or _infer_field_family(validation.fields),
        "expression": expression,
        "expression_hash": expression_hash(expression),
        "normalized_expression": normalize_expression(expression),
        "operators": validation.operators,
        "fields": validation.fields,
        "lookbacks": validation.lookbacks,
        "expression_valid": validation.is_valid,
        "validation_reasons": validation.reasons,
        "simulation_status": record.get("simulation_status") or record.get("status") or "",
        "result_status": record.get("result_status") or record.get("final_status") or record.get("status") or "",
        "is_completed": is_completed_record(record),
        "is_timeout": is_timeout,
        "sharpe": clean_metric_for_timeout(record, "sharpe"),
        "fitness": clean_metric_for_timeout(record, "fitness"),
        "returns": clean_metric_for_timeout(record, "returns"),
        "turnover": clean_metric_for_timeout(record, "turnover"),
        "drawdown": clean_metric_for_timeout(record, "drawdown"),
        "margin": clean_metric_for_timeout(record, "margin"),
        "long_count": clean_metric_for_timeout(record, "long_count"),
        "short_count": clean_metric_for_timeout(record, "short_count"),
        "notes": record.get("notes") or "",
        "auto_submit_allowed": False,
        "submitted_alpha": False,
    }


def _infer_field_family(fields: list[str]) -> str:
    text = " ".join(fields).lower()
    if "anl10_cpsnormal" in text:
        return "analyst_normal_forecast"
    if any(marker in text for marker in ("mdl", "qes", "sinc", "model", "score")):
        return "model_qes_score"
    return "unknown"


def _write_status_report(status: dict[str, Any]) -> None:
    lines = [
        "# Alpha Factory Status",
        "",
        f"- Version: {status['version']}",
        f"- Generated at: {status['generated_at']}",
        f"- Raw candidates: {status['raw_candidate_count']}",
        f"- Rejected memory: {status['rejected_memory_count']}",
        "- Auto submit allowed: false",
        "- WorldQuant API called: false",
        "- Submit Alpha called: false",
        "- Database modified: false",
        "",
        "## Inputs",
    ]
    for item in status["input_files"]:
        lines.append(
            f"- {item['path']}: {item['status']} ({item['record_count']} records, {item['malformed_lines']} malformed)"
        )
    STATUS_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
