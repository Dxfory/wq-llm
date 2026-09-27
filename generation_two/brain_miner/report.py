"""Read-only research report over an ExperimentStore."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any

from .store import ExperimentStore
from .stress import submission_picks

_TOP_FIELDS = (
    "id",
    "alpha_id",
    "expr",
    "region",
    "stage",
    "family",
    "dataset_id",
    "sharpe",
    "fitness",
    "turnover",
    "returns",
    "fail_names",
    "self_corr",
    "prod_corr",
    "submittable",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _label(value: object) -> str:
    if value is None or value == "":
        return "-"
    return str(value)


def _stage_key(row: dict) -> int:
    stage = row.get("stage")
    if stage is None:
        return 1
    return int(stage)


def _near_pass(row: dict, sharpe_min: float, fitness_min: float) -> bool:
    sharpe = _as_float(row.get("sharpe"))
    fitness = _as_float(row.get("fitness"))
    if sharpe is None or fitness is None:
        return False
    return sharpe >= sharpe_min and fitness >= fitness_min


def _blank_bucket() -> dict[str, Any]:
    return {
        "done": 0,
        "near_pass": 0,
        "is_pass": 0,
        "best_sharpe": None,
        "avg_sharpe": None,
        "_sum": 0.0,
        "_n": 0,
    }


def _group_sort(key: object) -> tuple:
    if isinstance(key, (int, float)) and not isinstance(key, bool):
        return (0, float(key))
    return (1, str(key))


def _finalize(bucket: dict[str, Any]) -> dict[str, Any]:
    count = bucket.pop("_n")
    total = bucket.pop("_sum")
    bucket["avg_sharpe"] = (total / count) if count else None
    return bucket


def _accumulate(
    rows: list[dict],
    key_fn,
    sharpe_min: float,
    fitness_min: float,
) -> dict[Any, dict[str, Any]]:
    groups: dict[Any, dict[str, Any]] = {}
    for row in rows:
        key = key_fn(row)
        bucket = groups.get(key)
        if bucket is None:
            bucket = _blank_bucket()
            groups[key] = bucket
        bucket["done"] += 1
        if _near_pass(row, sharpe_min, fitness_min):
            bucket["near_pass"] += 1
        if row.get("is_pass") == 1:
            bucket["is_pass"] += 1
        sharpe = _as_float(row.get("sharpe"))
        if sharpe is None:
            continue
        bucket["_sum"] += sharpe
        bucket["_n"] += 1
        best = bucket["best_sharpe"]
        if best is None or sharpe > float(best):
            bucket["best_sharpe"] = sharpe
    return {key: _finalize(groups[key]) for key in sorted(groups, key=_group_sort)}


def _top_sort_key(row: dict) -> tuple:
    sharpe = _as_float(row.get("sharpe"))
    ident = row.get("id")
    ident_key = ident if isinstance(ident, int) else 0
    if sharpe is None:
        return (1, 0.0, ident_key)
    return (0, -sharpe, ident_key)


def _rate(count: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return count / total


def build_report(
    store: ExperimentStore,
    *,
    top_n: int = 20,
    near_pass_sharpe: float = 1.2,
    near_pass_fitness: float = 0.8,
) -> dict[str, Any]:
    counts = store.counts_by_status()
    done_count = int(counts.get("done", 0))
    error_count = int(counts.get("error", 0))
    done = store.done_rows()
    near_count = sum(1 for row in done if _near_pass(row, near_pass_sharpe, near_pass_fitness))
    pass_count = sum(1 for row in done if row.get("is_pass") == 1)
    ranked = sorted(done, key=_top_sort_key)
    top = [{field: row.get(field) for field in _TOP_FIELDS} for row in ranked[: max(top_n, 0)]]
    fail_counts: Counter[str] = Counter()
    for row in done:
        for part in str(row.get("fail_names") or "").split(","):
            name = part.strip()
            if name:
                fail_counts[name] += 1
    submit_checked = int(
        store.query("SELECT COUNT(*) AS n FROM experiments WHERE checked_at IS NOT NULL")[0]["n"]
    )
    submittable = int(
        store.query("SELECT COUNT(*) AS n FROM experiments WHERE submittable = 1")[0]["n"]
    )
    recent_errors = store.query(
        """
        SELECT id, expr, error
        FROM experiments
        WHERE status = 'error'
        ORDER BY finished_at DESC, id DESC
        LIMIT 10
        """
    )
    return {
        "generated_at": _utc_now(),
        "totals": {
            "counts_by_status": counts,
            "done": done_count,
            "errors": error_count,
            "error_rate": error_count / max(1, done_count + error_count),
        },
        "near_pass": {"count": near_count, "rate": _rate(near_count, done_count)},
        "is_pass": {"count": pass_count, "rate": _rate(pass_count, done_count)},
        "submit_checked": submit_checked,
        "submittable": submittable,
        "submission_picks": submission_picks(store.submittable_rows()),
        "top": top,
        "by_dataset": _accumulate(
            done,
            lambda row: _label(row.get("dataset_id")),
            near_pass_sharpe,
            near_pass_fitness,
        ),
        "by_family": _accumulate(
            done,
            lambda row: _label(row.get("family")),
            near_pass_sharpe,
            near_pass_fitness,
        ),
        "by_stage": _accumulate(done, _stage_key, near_pass_sharpe, near_pass_fitness),
        "fail_check_counts": dict(sorted(fail_counts.items())),
        "recent_errors": recent_errors,
    }


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        text = format(value, ".6g")
    else:
        text = str(value)
    return text.replace("|", "/").replace("\n", " ")


def _table(headers: list[str], rows: list[list[object]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(value) for value in row) + " |")
    return lines


def render_markdown(report: dict) -> str:
    totals = report["totals"]
    counts = totals.get("counts_by_status") or {}
    status_bits = ", ".join(f"{key}={counts[key]}" for key in sorted(counts))
    near = report["near_pass"]
    passed = report["is_pass"]
    lines = [
        "# BRAIN miner report",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- done: {totals['done']}",
        f"- errors: {totals['errors']}",
        f"- error_rate: {totals['error_rate']:.4f}",
        f"- counts: {status_bits}",
        f"- near_pass: {near['count']} ({near['rate']:.4f})",
        f"- is_pass: {passed['count']} ({passed['rate']:.4f})",
        f"- submit_checked: {report['submit_checked']}",
        f"- submittable: {report['submittable']}",
        "",
        "## Submit one",
        "",
        "One alpha per signal family. Decay and blend-weight copies stay in `also`.",
        "",
    ]
    picks = report.get("submission_picks") or []
    if picks:
        lines.extend(
            _table(
                ["alpha_id", "score", "sharpe", "fitness", "turnover", "prod_corr", "family_size", "also", "reasons"],
                [
                    [
                        row.get("alpha_id"),
                        row.get("score"),
                        row.get("sharpe"),
                        row.get("fitness"),
                        row.get("turnover"),
                        row.get("prod_corr"),
                        row.get("family_size"),
                        ", ".join(row.get("also") or []),
                        "; ".join(row.get("reasons") or []),
                    ]
                    for row in picks
                ],
            )
        )
    else:
        lines.append("none yet")
    lines.extend(["", "## Top", ""])
    lines.extend(
        _table(
            list(_TOP_FIELDS),
            [[row.get(field) for field in _TOP_FIELDS] for row in report["top"]],
        )
    )
    lines.extend(["", "## By dataset", ""])
    dataset_rows = []
    for key in sorted(report["by_dataset"], key=_group_sort):
        stats = report["by_dataset"][key]
        dataset_rows.append(
            [
                key,
                stats["done"],
                stats["near_pass"],
                stats["is_pass"],
                stats["best_sharpe"],
                stats["avg_sharpe"],
            ]
        )
    lines.extend(
        _table(
            ["dataset", "done", "near_pass", "is_pass", "best_sharpe", "avg_sharpe"],
            dataset_rows,
        )
    )
    lines.append("")
    return "\n".join(lines)


__all__ = ["build_report", "render_markdown"]
