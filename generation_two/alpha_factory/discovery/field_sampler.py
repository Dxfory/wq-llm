"""Field selection helpers for Alpha Factory discovery."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from generation_two.alpha_factory.common import CONFIG_DIR, parse_simple_yaml


DISCOVERY_FIELD = "anl10_cpsnormal_increase_fy1"
INVALID_FIELDS = {"fnd44_cashflow_accruals"}
KNOWN_WEAK_DIRECTION_FIELDS = {"mdl140_qes_sinc_comp"}


@dataclass(frozen=True)
class FieldChoice:
    field: str
    field_family: str


def load_field_choices(config_dir: Path = CONFIG_DIR, discovery_field: str = DISCOVERY_FIELD) -> tuple[list[FieldChoice], dict[str, int]]:
    """Return allowed discovery fields and exclusion counts.

    Discovery v1 is intentionally scoped to one analyst normal forecast field.
    The broader config is still read so invalid and known-weak fields are
    rejected before candidate construction.
    """

    config = parse_simple_yaml(config_dir / "fields.yaml")
    allowed_fields = [str(field) for field in config.get("allowed_fields", [])]
    family_map = _family_lookup(config.get("field_families", {}))
    exclusions = {
        "not_discovery_field": 0,
        "invalid_field": 0,
        "known_weak_direction_field": 0,
        "unknown_field_family": 0,
    }
    choices: list[FieldChoice] = []

    for field in allowed_fields:
        if field in INVALID_FIELDS:
            exclusions["invalid_field"] += 1
            continue
        if field in KNOWN_WEAK_DIRECTION_FIELDS:
            exclusions["known_weak_direction_field"] += 1
            continue
        if field != discovery_field:
            exclusions["not_discovery_field"] += 1
            continue
        field_family = family_map.get(field)
        if not field_family:
            exclusions["unknown_field_family"] += 1
            continue
        choices.append(FieldChoice(field=field, field_family=field_family))

    return choices, exclusions


def _family_lookup(field_families: Any) -> dict[str, str]:
    lookup: dict[str, str] = {}
    if not isinstance(field_families, dict):
        return lookup
    for family, fields in field_families.items():
        if not isinstance(fields, list):
            continue
        for field in fields:
            lookup[str(field)] = str(family)
    return lookup
