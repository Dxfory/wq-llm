"""Build manual-review submit shortlist from validated Alpha Factory factors."""

from __future__ import annotations

from typing import Any

from generation_two.alpha_factory.common import (
    SHORTLIST_REPORT_PATH,
    SUBMIT_SHORTLIST_PATH,
    VALIDATED_FACTOR_POOL_PATH,
    get_metric,
    read_csv_count,
    read_jsonl,
    utc_now,
    write_csv,
)
from generation_two.alpha_factory.validation.brain_compliance import compliance_report, load_submit_thresholds


SHORTLIST_FIELDS = [
    "factor_id",
    "alpha_id",
    "expression",
    "field_family",
    "sharpe",
    "fitness",
    "returns",
    "turnover",
    "drawdown",
    "quality_score",
    "risk_score",
    "manual_review_only",
    "auto_submit_allowed",
    "reasons",
]


def build_submit_shortlist(generated_at: str | None = None) -> dict[str, Any]:
    generated_at = generated_at or utc_now()
    factors, malformed = read_jsonl(VALIDATED_FACTOR_POOL_PATH)
    rows: list[dict[str, Any]] = []
    rejected_reasons: dict[str, int] = {}
    for factor in factors:
        report = compliance_report(factor)
        if report["submit_shortlist_eligible"]:
            rows.append(_shortlist_row(factor, []))
        else:
            for reason in report["reasons"]:
                rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1

    rows = sorted(rows, key=lambda item: (-(float(item.get("sharpe") or 0)), item["factor_id"]))
    count = write_csv(SUBMIT_SHORTLIST_PATH, rows, SHORTLIST_FIELDS)
    summary = {
        "generated_at": generated_at,
        "validated_factor_count": len(factors),
        "malformed_input_lines": malformed,
        "submit_shortlist_count": count,
        "thresholds": load_submit_thresholds(),
        "rejected_reasons": rejected_reasons,
        "auto_submit_allowed": False,
        "manual_review_only": True,
    }
    _write_report(summary, rows)
    return summary


def _shortlist_row(factor: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
    return {
        "factor_id": factor.get("factor_id") or "",
        "alpha_id": factor.get("alpha_id") or "",
        "expression": factor.get("expression") or "",
        "field_family": factor.get("field_family") or "",
        "sharpe": get_metric(factor, "sharpe"),
        "fitness": get_metric(factor, "fitness"),
        "returns": get_metric(factor, "returns"),
        "turnover": get_metric(factor, "turnover"),
        "drawdown": get_metric(factor, "drawdown"),
        "quality_score": factor.get("quality_score") or "",
        "risk_score": factor.get("risk_score") or "",
        "manual_review_only": True,
        "auto_submit_allowed": False,
        "reasons": ";".join(reasons),
    }


def _write_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Submit Shortlist",
        "",
        f"- Generated at: {summary['generated_at']}",
        f"- Shortlist rows: {summary['submit_shortlist_count']}",
        "- Manual review only: true",
        "- Auto submit allowed: false",
        "- Submit Alpha called: false",
        "",
        "## Thresholds",
    ]
    for key, value in summary["thresholds"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Rows"])
    for row in rows:
        lines.append(f"- {row['factor_id']}: Sharpe={row['sharpe']}, Fitness={row['fitness']}")
    if not rows:
        lines.append("- none")
    lines.extend(["", "## Rejection Reasons"])
    for reason, count in sorted(summary["rejected_reasons"].items()):
        lines.append(f"- {reason}: {count}")
    if not summary["rejected_reasons"]:
        lines.append("- none")
    SHORTLIST_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def submit_shortlist_count() -> int:
    return read_csv_count(SUBMIT_SHORTLIST_PATH)
