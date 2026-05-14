"""Manual review tool for pending compiler knowledge changes."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

BLOCKED_TS_OPERATORS = {
    "ts_add",
    "ts_subtract",
    "ts_multiply",
    "ts_divide",
    "ts_log",
    "ts_sqrt",
}


def review_compiler_knowledge(
    approved_path: Path = None,
    pending_path: Path = None,
) -> Dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    approved_path = Path(approved_path) if approved_path else root / "core" / "compiler_knowledge.json"
    pending_path = Path(pending_path) if pending_path else root / "core" / "compiler_knowledge_pending.json"

    approved = _load_json(approved_path)
    pending = _load_json(pending_path)
    approved_text = _canonical_json(approved)
    pending_text = _canonical_json(pending)
    issues = _blocked_pattern_issues(pending)

    return {
        "approved_path": str(approved_path),
        "pending_path": str(pending_path),
        "has_changes": approved_text != pending_text,
        "approved_rule_count": _count_rules(approved),
        "pending_rule_count": _count_rules(pending),
        "issues": issues,
        "accepted": not issues,
    }


def _load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _count_rules(value: Any) -> int:
    if isinstance(value, dict):
        for key in ("rules", "pending_rules", "compiler_rules", "fix_rules"):
            if isinstance(value.get(key), list):
                return len(value[key])
    if isinstance(value, list):
        return len(value)
    return 0


def _blocked_pattern_issues(value: Any) -> List[str]:
    issues = []
    text = json.dumps(value, sort_keys=True).lower()
    for operator in sorted(BLOCKED_TS_OPERATORS):
        if re.search(r"\b" + re.escape(operator) + r"\b", text):
            issues.append(f"blocked guessed ts operator: {operator}")

    for rule in _iter_rule_dicts(value):
        source = _first_text(rule, ("from", "source", "operator", "bad", "original", "pattern"))
        target = _first_text(rule, ("to", "target", "replacement", "fixed", "rewrite"))
        if source and target:
            source = source.strip().lower()
            target = target.strip().lower()
            if not source.startswith("ts_") and re.search(r"\bts_[a-z0-9_]+\b", target):
                issues.append(f"blocked unknown-to-ts rewrite: {source} -> {target}")

    return sorted(set(issues))


def _iter_rule_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _iter_rule_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_rule_dicts(child)


def _first_text(rule: Dict[str, Any], keys) -> str:
    for key in keys:
        value = rule.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Review pending compiler knowledge changes.")
    parser.add_argument("--approved", type=Path, default=None)
    parser.add_argument("--pending", type=Path, default=None)
    args = parser.parse_args()

    result = review_compiler_knowledge(args.approved, args.pending)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
