"""Inspect the P11 Template Lab runtime safety lock."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_runtime_safety import (  # noqa: E402
    DEFAULT_RUNTIME_MODE_PATH,
    build_safety_status,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect Template Lab P11 runtime safety status.")
    parser.add_argument("--runtime-mode", default=str(DEFAULT_RUNTIME_MODE_PATH))
    parser.add_argument("--allow-live-simulation", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    status = build_safety_status(
        runtime_mode_path=args.runtime_mode,
        allow_live_simulation=bool(args.allow_live_simulation),
    )
    print(f"Runtime mode: {status['mode']}")
    print(f"Submit allowed: {status['submit_allowed']}")
    print(f"Poll allowed: {status['poll_allowed']}")
    print(f"WorldQuant API allowed: {status['worldquant_api_allowed']}")
    print(f"Submit Alpha allowed: {status['submit_alpha_allowed']}")
    print(f"Requires explicit live unlock: {status['requires_explicit_live_unlock']}")
    print(f"CLI unlock flag present: {status['allow_live_simulation_flag_present']}")
    print(f"Env unlock required: {status['live_unlock_env_var']}={status['live_unlock_env_value_required']}")
    print(f"Env unlock present: {status['live_unlock_env_present']}")
    print(f"Live unlock satisfied: {status['live_unlock_satisfied']}")
    print(f"Recommended next safe command: {status['recommended_next_safe_command']}")
    if args.verbose:
        print(f"Runtime mode path: {status['runtime_mode_path']}")
        print(status["blocked_message"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
