"""Create a P11C manual local pending decision template."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_pending_decision import (  # noqa: E402
    DEFAULT_DECISIONS,
    DEFAULT_RECONCILIATION_AUDIT,
    DEFAULT_RECONCILIATION_STATE,
    DEFAULT_RUNTIME_MODE,
    create_pending_decision_template,
    write_pending_decision_template,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create Template Lab pending decision template.")
    parser.add_argument("--reconciliation-state", default=str(DEFAULT_RECONCILIATION_STATE))
    parser.add_argument("--reconciliation-audit", default=str(DEFAULT_RECONCILIATION_AUDIT))
    parser.add_argument("--runtime-mode", default=str(DEFAULT_RUNTIME_MODE))
    parser.add_argument("--out", default=str(DEFAULT_DECISIONS))
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    template = create_pending_decision_template(
        reconciliation_state_path=args.reconciliation_state,
        reconciliation_audit_path=args.reconciliation_audit,
        runtime_mode_path=args.runtime_mode,
    )
    out = write_pending_decision_template(template, out_path=args.out)
    print(f"Pending decision template: {out}")
    print(f"Decisions created: {len(template.get('decisions', []))}")
    print("WorldQuant API called: False")
    print("Simulation submit/poll called: False")
    print("Submit Alpha called: False")
    print("LLM called: False")
    print("DB modified: False")
    if args.verbose:
        for row in template.get("decisions", []):
            print(f"{row['queue_id']}: {row['decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
