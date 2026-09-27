"""Load offline hypothesis libraries and enqueue their FASTEXPR candidates."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .fastexpr import ParseError, identifiers, negate, parse, substitute, to_source
from .templates import Candidate

DEFAULT_LIBRARY_DIR = Path(__file__).parent / "resources" / "hypotheses"

_UNITS = frozenset(
    {
        "currency_amount",
        "per_share",
        "ratio",
        "percent",
        "count",
        "score",
        "rank",
        "price",
        "volume",
        "date",
        "identifier",
        "categorical",
        "other",
    }
)
_FREQUENCIES = frozenset(
    {"daily", "weekly", "monthly", "quarterly", "annual", "irregular", "unknown"}
)
_DIRECTIONS = frozenset({"positive", "negative", "unknown"})
_FIELD_TYPES = frozenset({"MATRIX", "VECTOR"})
_NEUTRALIZATIONS = frozenset({"SECTOR", "INDUSTRY", "SUBINDUSTRY", "MARKET", "STATISTICAL"})
_FIELD_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SLUG = re.compile(r"[^a-z0-9]+")
_TOP_KEYS = ("region", "universe", "delay", "generated_by", "datasets")
_DATASET_KEYS = ("summary", "field_types", "annotations", "hypotheses")
_ANNOTATION_KEYS = ("concept", "unit", "update_frequency", "signal_candidate", "direction")
_HYPOTHESIS_KEYS = ("name", "rationale", "template", "fields", "expected_sign")
_SETTING_KEYS = frozenset({"decay", "neutralization", "truncation"})


def library_path(region: str, delay: int, universe: str) -> Path:
    return DEFAULT_LIBRARY_DIR / f"{region}_{delay}_{universe}.json"


def load_library(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("library must be a JSON object")
    _validate_library(data)
    return data


def field_types(library: Mapping[str, Any], dataset_id: str) -> dict[str, str]:
    dataset = _dataset(library, dataset_id)
    raw = dataset["field_types"]
    if not isinstance(raw, Mapping):
        raise ValueError(f"{dataset_id}: field_types must be an object")
    return {str(field_id): str(kind) for field_id, kind in raw.items()}


def library_candidates(
    library: Mapping[str, Any],
    dataset_id: str,
    *,
    priority: float = 45.0,
) -> list[Candidate]:
    dataset = _dataset(library, dataset_id)
    hypotheses = dataset.get("hypotheses") or []
    candidates: list[Candidate] = []
    for hypothesis in hypotheses:
        template = hypothesis["template"]
        family = f"library:{_slug(str(hypothesis['name']))}"
        settings = hypothesis.get("settings", {})
        for field_id in hypothesis["fields"]:
            expr = to_source(substitute(template, {"X": field_id}))
            if hypothesis.get("expected_sign") == "negative":
                expr = negate(expr)
            candidates.append(
                Candidate(
                    expr=expr,
                    stage=1,
                    origin="library",
                    family=family,
                    priority=priority,
                    fields=(str(field_id),),
                    settings_overrides=settings,
                )
            )
    return candidates


def enqueue_library(
    pipeline: Any,
    library: Mapping[str, Any],
    dataset_ids: Sequence[str] | None = None,
    *,
    priority: float = 45.0,
) -> dict[str, int]:
    selected = list(library["datasets"]) if dataset_ids is None else list(dataset_ids)
    counts: dict[str, int] = {}
    for dataset_id in selected:
        pipeline.register_fields(field_types(library, dataset_id))
        added = pipeline.enqueue(
            library_candidates(library, dataset_id, priority=priority),
            base_settings=pipeline.base_settings(),
            dataset_id=dataset_id,
        )
        pipeline.store.kv_set(f"library_enqueued:{dataset_id}", added)
        counts[dataset_id] = int(added)
    return counts


def _dataset(library: Mapping[str, Any], dataset_id: str) -> Mapping[str, Any]:
    datasets = library.get("datasets")
    if not isinstance(datasets, Mapping) or dataset_id not in datasets:
        raise ValueError(f"unknown dataset: {dataset_id}")
    dataset = datasets[dataset_id]
    if not isinstance(dataset, Mapping):
        raise ValueError(f"{dataset_id}: dataset must be an object")
    return dataset


def _slug(name: str) -> str:
    slug = _SLUG.sub("_", name.strip().lower()).strip("_")
    return slug[:80] or "template"


def _validate_library(data: Mapping[str, Any]) -> None:
    for key in _TOP_KEYS:
        if key not in data:
            raise ValueError(f"missing key: {key}")
    _require_text(data["region"], "region")
    _require_text(data["universe"], "universe")
    if not _is_int(data["delay"]):
        raise ValueError("delay must be an integer")
    _require_text(data["generated_by"], "generated_by")
    datasets = data["datasets"]
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("datasets must be a non-empty object")
    for dataset_id, dataset in datasets.items():
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise ValueError("dataset id must be a non-empty string")
        if not isinstance(dataset, dict):
            raise ValueError(f"{dataset_id}: dataset must be an object")
        _validate_dataset(dataset_id, dataset)


def _validate_dataset(dataset_id: str, dataset: Mapping[str, Any]) -> None:
    for key in _DATASET_KEYS:
        if key not in dataset:
            raise ValueError(f"{dataset_id}: missing key: {key}")
    _require_text(dataset["summary"], f"{dataset_id}.summary")
    types = dataset["field_types"]
    annotations = dataset["annotations"]
    hypotheses = dataset["hypotheses"]
    if not isinstance(types, dict) or not types:
        raise ValueError(f"{dataset_id}: field_types must be a non-empty object")
    if not isinstance(annotations, dict):
        raise ValueError(f"{dataset_id}: annotations must be an object")
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError(f"{dataset_id}: hypotheses must be a non-empty list")
    for field_id, kind in types.items():
        _require_field_id(field_id, dataset_id)
        if kind not in _FIELD_TYPES:
            raise ValueError(f"{dataset_id}: bad enum for field type: {kind}")
    if set(annotations) != set(types):
        missing = sorted(set(types) - set(annotations))
        extra = sorted(set(annotations) - set(types))
        detail = missing or extra
        raise ValueError(f"{dataset_id}: annotations must match field_types, mismatch {detail}")
    for field_id, annotation in annotations.items():
        _validate_annotation(dataset_id, str(field_id), annotation)
    for index, hypothesis in enumerate(hypotheses):
        if not isinstance(hypothesis, dict):
            raise ValueError(f"{dataset_id}: hypothesis {index} must be an object")
        _validate_hypothesis(dataset_id, hypothesis, types)


def _validate_annotation(dataset_id: str, field_id: str, annotation: Any) -> None:
    if not isinstance(annotation, dict):
        raise ValueError(f"{dataset_id}.{field_id}: annotation must be an object")
    for key in _ANNOTATION_KEYS:
        if key not in annotation:
            raise ValueError(f"{dataset_id}.{field_id}: missing key: {key}")
    _require_text(annotation["concept"], f"{dataset_id}.{field_id}.concept")
    _require_enum(annotation["unit"], _UNITS, f"{dataset_id}.{field_id}.unit")
    _require_enum(
        annotation["update_frequency"],
        _FREQUENCIES,
        f"{dataset_id}.{field_id}.update_frequency",
    )
    if not isinstance(annotation["signal_candidate"], bool):
        raise ValueError(f"{dataset_id}.{field_id}: signal_candidate must be a bool")
    _require_enum(annotation["direction"], _DIRECTIONS, f"{dataset_id}.{field_id}.direction")


def _validate_hypothesis(
    dataset_id: str,
    hypothesis: Mapping[str, Any],
    types: Mapping[str, str],
) -> None:
    for key in _HYPOTHESIS_KEYS:
        if key not in hypothesis:
            raise ValueError(f"{dataset_id}: hypothesis missing key: {key}")
    _require_text(hypothesis["name"], f"{dataset_id}.hypothesis.name")
    _require_text(hypothesis["rationale"], f"{dataset_id}.hypothesis.rationale")
    template = hypothesis["template"]
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"{dataset_id}: hypothesis template must be a string")
    try:
        node = parse(template)
    except ParseError as exc:
        raise ValueError(f"{dataset_id}: template does not parse: {exc}") from exc
    if "X" not in identifiers(node):
        raise ValueError(f"{dataset_id}: template without slot X")
    _require_enum(hypothesis["expected_sign"], _DIRECTIONS, f"{dataset_id}.expected_sign")
    fields = hypothesis["fields"]
    if not isinstance(fields, list) or not 3 <= len(fields) <= 20:
        raise ValueError(f"{dataset_id}: hypothesis fields must list 3 to 20 field ids")
    seen: set[str] = set()
    for field_id in fields:
        if not isinstance(field_id, str) or field_id not in types:
            raise ValueError(f"{dataset_id}: field {field_id} is not listed in field_types")
        if field_id in seen:
            raise ValueError(f"{dataset_id}: duplicate field {field_id}")
        seen.add(field_id)
    if "settings" in hypothesis:
        _validate_settings(dataset_id, hypothesis["settings"])


def _validate_settings(dataset_id: str, settings: Any) -> None:
    if not isinstance(settings, dict):
        raise ValueError(f"{dataset_id}: settings must be an object")
    unknown = set(settings) - _SETTING_KEYS
    if unknown:
        raise ValueError(f"{dataset_id}: bad settings keys: {sorted(unknown)}")
    if "decay" in settings and (not _is_int(settings["decay"]) or not 0 <= settings["decay"] <= 20):
        raise ValueError(f"{dataset_id}: bad enum for decay")
    if "neutralization" in settings:
        _require_enum(settings["neutralization"], _NEUTRALIZATIONS, f"{dataset_id}.neutralization")
    truncation = settings.get("truncation")
    if "truncation" in settings and (
        not _is_number(truncation) or not 0.01 <= float(truncation) <= 0.1
    ):
        raise ValueError(f"{dataset_id}: bad enum for truncation")


def _require_text(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")


def _require_field_id(field_id: Any, dataset_id: str) -> None:
    if not isinstance(field_id, str) or _FIELD_ID.fullmatch(field_id) is None:
        raise ValueError(f"{dataset_id}: bad field id: {field_id}")


def _require_enum(value: Any, allowed: frozenset[str], label: str) -> None:
    if value not in allowed:
        raise ValueError(f"bad enum for {label}: {value}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


__all__ = [
    "DEFAULT_LIBRARY_DIR",
    "enqueue_library",
    "field_types",
    "library_candidates",
    "library_path",
    "load_library",
]
