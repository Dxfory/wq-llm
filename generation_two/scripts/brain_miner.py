#!/usr/bin/env python3
"""Standalone launcher for the BRAIN miner (avoids importing the legacy generation_two package)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_miner.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
