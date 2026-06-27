"""Compatibility wrapper for Phase 4 local result imports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from generation_two.alpha_factory.memory.result_store import import_simulation_results


def import_local_simulation_results(
    input_paths: list[Path] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    return import_simulation_results(input_paths=input_paths, generated_at=generated_at)
