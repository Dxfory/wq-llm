"""Cached BRAIN data catalog: datasets, fields and field types."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

USABLE_FIELD_TYPES = frozenset({"MATRIX", "VECTOR"})


class CatalogSource(Protocol):
    def datasets(self, region: str, delay: int, universe: str) -> list[dict[str, Any]]: ...

    def data_fields(self, region: str, delay: int, universe: str, *, dataset_id: str | None = None) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class DatasetScore:
    dataset_id: str
    score: float
    value_score: float
    coverage: float
    alpha_per_field: float
    field_count: int
    pyramid_multiplier: float
    category: str


def score_dataset(ds: dict[str, Any]) -> DatasetScore:
    value = float(ds.get("valueScore") or 0.0)
    coverage = float(ds.get("coverage") or 0.0)
    fields = max(1, int(ds.get("fieldCount") or 1))
    alpha_per_field = float(ds.get("alphaCount") or 0) / fields
    pyramid = float(ds.get("pyramidMultiplier") or 1.0)
    score = value + 2.0 * coverage - math.log10(1.0 + alpha_per_field) + 2.0 * (pyramid - 1.0)
    category = ((ds.get("category") or {}).get("id")) if isinstance(ds.get("category"), dict) else str(ds.get("category") or "")
    return DatasetScore(str(ds.get("id")), round(score, 4), value, coverage, round(alpha_per_field, 3), fields, pyramid, category)


class Catalog:
    def __init__(self, source: CatalogSource | None, root: Path, region: str, delay: int, universe: str, *, max_age_days: float = 14.0):
        self.source = source
        self.region = region
        self.delay = int(delay)
        self.universe = universe
        self.dir = Path(root) / f"{region}_{self.delay}_{universe}"
        self.max_age = max_age_days * 86400.0

    def _read(self, path: Path) -> Any | None:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if time.time() - float(payload.get("fetched_at", 0)) > self.max_age:
            return None
        return payload.get("items")

    def _write(self, path: Path, items: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fetched_at": time.time(), "items": items}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def datasets(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        path = self.dir / "datasets.json"
        items = None if refresh else self._read(path)
        if items is None:
            if self.source is None:
                return []
            items = self.source.datasets(self.region, self.delay, self.universe)
            self._write(path, items)
        return items

    def dataset(self, dataset_id: str) -> dict[str, Any] | None:
        return next((d for d in self.datasets() if d.get("id") == dataset_id), None)

    def fields(self, dataset_id: str, *, refresh: bool = False) -> list[dict[str, Any]]:
        path = self.dir / "fields" / f"{dataset_id}.json"
        items = None if refresh else self._read(path)
        if items is None:
            if self.source is None:
                return []
            items = self.source.data_fields(self.region, self.delay, self.universe, dataset_id=dataset_id)
            self._write(path, items)
        return items

    def cached_dataset_ids(self) -> list[str]:
        folder = self.dir / "fields"
        return sorted(p.stem for p in folder.glob("*.json")) if folder.exists() else []

    def field_types(self, dataset_ids: Iterable[str] | None = None) -> dict[str, str]:
        types: dict[str, str] = {}
        for dataset_id in dataset_ids if dataset_ids is not None else self.cached_dataset_ids():
            for f in self.fields(dataset_id):
                if f.get("id") and f.get("type"):
                    types[str(f["id"])] = str(f["type"])
        return types

    def ranked_datasets(
        self,
        *,
        min_coverage: float = 0.5,
        min_fields: int = 3,
        categories: Iterable[str] | None = None,
        exclude: Iterable[str] = (),
    ) -> list[DatasetScore]:
        allowed = {c.lower() for c in categories} if categories else None
        excluded = set(exclude)
        scored = []
        for ds in self.datasets():
            s = score_dataset(ds)
            if s.dataset_id in excluded or s.coverage < min_coverage or s.field_count < min_fields:
                continue
            if allowed is not None and s.category.lower() not in allowed:
                continue
            scored.append(s)
        scored.sort(key=lambda s: (-s.score, s.dataset_id))
        return scored

    def usable_fields(
        self, dataset_id: str, *, min_coverage: float = 0.3, limit: int | None = None
    ) -> list[dict[str, Any]]:
        rows = [
            f
            for f in self.fields(dataset_id)
            if f.get("type") in USABLE_FIELD_TYPES and float(f.get("coverage") or 0.0) >= min_coverage
        ]
        rows.sort(key=lambda f: (int(f.get("alphaCount") or 0), -float(f.get("coverage") or 0.0), str(f.get("id"))))
        return rows[:limit] if limit else rows
