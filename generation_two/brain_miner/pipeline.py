"""Result-driven follow-up logic for the mining loop."""

from __future__ import annotations

import logging
import threading
from dataclasses import replace
from typing import Any, Iterable, Mapping, Sequence

from .catalog import Catalog
from .config import COST_ASYMMETRIC_REGIONS, MinerConfig
from .fastexpr import canonical_hash, negate
from .store import ExperimentStore
from .templates import (
    Candidate,
    combo_candidates,
    expansion_candidates,
    group_candidates,
    probe_candidates,
    refine_candidates,
)
from .typesys import ExpressionValidator

logger = logging.getLogger(__name__)

URGENT = 100.0
MAX_REFINE_DEPTH = 2
COMBO_MAX_OPERATORS = 32


def effective(row: Mapping[str, Any]) -> tuple[int, float, float]:
    """Sign and metrics after the free sign flip (not free where PnL includes costs)."""
    sharpe = row.get("sharpe")
    fitness = row.get("fitness") or 0.0
    if sharpe is None:
        return 1, 0.0, 0.0
    if sharpe < 0 and row.get("region") not in COST_ASYMMETRIC_REGIONS:
        return -1, -float(sharpe), -float(fitness)
    return 1, float(sharpe), float(fitness)


class Pipeline:
    def __init__(
        self,
        store: ExperimentStore,
        config: MinerConfig,
        *,
        catalog: Catalog | None = None,
        validator: ExpressionValidator | None = None,
    ):
        self.store = store
        self.config = config
        self.catalog = catalog
        self._lock = threading.RLock()
        self.field_types: dict[str, str] = dict(catalog.field_types()) if catalog else {}
        self.validator = validator or ExpressionValidator(
            self.field_types, max_lookback=config.max_lookback, max_operators=config.max_operators
        )
        self.rejected = 0
        self._loaded_datasets: set[str] = set(getattr(catalog, "cached_dataset_ids", lambda: [])()) if catalog else set()

    def ensure_dataset_fields(self, dataset_id: str | None) -> None:
        if not dataset_id or self.catalog is None or dataset_id in self._loaded_datasets:
            return
        self._loaded_datasets.add(dataset_id)
        self.register_fields(self.catalog.field_types([dataset_id]))

    def register_fields(self, field_types: Mapping[str, str]) -> None:
        with self._lock:
            new = {k: v for k, v in field_types.items() if self.field_types.get(k) != v}
            if new:
                self.field_types.update(new)
                self.validator = self.validator.with_fields(new)

    def base_settings(self, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
        settings = self.config.base_settings.as_dict()
        settings.update({k: v for k, v in (overrides or {}).items() if v is not None})
        return settings

    def enqueue(
        self,
        candidates: Iterable[Candidate],
        *,
        base_settings: Mapping[str, Any],
        dataset_id: str | None,
        parent_id: int | None = None,
        limit: int | None = None,
        max_operators: int | None = None,
    ) -> int:
        items = []
        with self._lock:
            validator = self.validator
            if max_operators is not None:
                validator = ExpressionValidator(
                    self.field_types, max_lookback=self.config.max_lookback, max_operators=max_operators
                )
        for cand in candidates:
            result = validator.validate(cand.expr)
            if not result.ok:
                self.rejected += 1
                logger.debug("rejected candidate %s: %s", cand.expr, "; ".join(result.errors))
                continue
            settings = {**dict(base_settings), **dict(cand.settings_overrides)}
            items.append(
                {
                    "expr": result.canonical,
                    "settings": settings,
                    "expr_hash": canonical_hash(result.canonical),
                    "stage": cand.stage,
                    "family": cand.family,
                    "dataset_id": dataset_id,
                    "fields": list(cand.fields) or list(result.fields),
                    "parent_id": parent_id,
                    "origin": cand.origin,
                    "priority": cand.priority,
                    "meta": dict(cand.meta) or None,
                }
            )
            if limit is not None and len(items) >= limit:
                break
        return self.store.add_candidates(items) if items else 0

    def seed_dataset(
        self,
        dataset_id: str,
        *,
        max_fields: int | None = None,
        settings_overrides: Mapping[str, Any] | None = None,
        min_coverage: float = 0.3,
    ) -> int:
        if self.catalog is None:
            raise RuntimeError("seeding requires a catalog")
        fields = self.catalog.usable_fields(dataset_id, min_coverage=min_coverage, limit=max_fields)
        self.register_fields({str(f["id"]): str(f["type"]) for f in fields})
        settings = self.base_settings(settings_overrides)
        added = 0
        for f in fields:
            added += self.enqueue(
                probe_candidates(str(f["id"]), str(f["type"]), dataset_id=dataset_id),
                base_settings=settings,
                dataset_id=dataset_id,
            )
        seeded = set(self.store.kv_get("seeded_datasets", []) or [])
        seeded.add(dataset_id)
        self.store.kv_set("seeded_datasets", sorted(seeded))
        library_added = self.enqueue_library_for(dataset_id)
        logger.info("seeded %s: %d fields, %d probe candidates, %d library candidates", dataset_id, len(fields), added, library_added)
        return added + library_added

    def enqueue_library_for(self, dataset_id: str | None = None) -> int:
        """Enqueue offline-researched hypothesis templates for one dataset (or all) if a library exists."""
        try:
            from .hypothesis_library import enqueue_library, library_path, load_library
        except ImportError:
            return 0
        s = self.config.base_settings
        path = library_path(s.region, s.delay, s.universe)
        if not path.exists():
            path = library_path(s.region, s.delay, "TOP3000")
        if not path.exists():
            return 0
        try:
            library = load_library(path)
        except ValueError as exc:
            logger.warning("hypothesis library %s is invalid: %s", path, exc)
            return 0
        datasets = library.get("datasets") or {}
        targets = [dataset_id] if dataset_id else list(datasets)
        targets = [d for d in targets if d in datasets]
        if not targets:
            return 0
        return sum(enqueue_library(self, library, targets).values())

    def auto_seed(
        self,
        *,
        max_fields: int | None = None,
        categories: Sequence[str] | None = None,
        exclude: Iterable[str] = (),
    ) -> str | None:
        if self.catalog is None:
            return None
        seeded_list = list(self.store.kv_get("seeded_datasets", []) or [])
        seeded = set(seeded_list) | set(exclude)
        ranked = list(self.catalog.ranked_datasets(categories=categories, exclude=seeded))
        category_counts: dict[str, int] = {}
        for ds_id in seeded_list:
            cat = self._dataset_category(ds_id)
            category_counts[cat] = category_counts.get(cat, 0) + 1
        ranked.sort(key=lambda ds: category_counts.get(getattr(ds, "category", ""), 0))
        for ds in ranked:
            added = self.seed_dataset(ds.dataset_id, max_fields=max_fields or self.config.auto_seed_fields_per_dataset)
            if added:
                return ds.dataset_id
        return None

    def _field_key(self, kind: str, row: Mapping[str, Any], field_id: str) -> str:
        return f"{kind}:{row.get('region')}:{field_id}"

    def followup_count(self, field_id: str) -> int:
        rows = self.store.query(
            "SELECT COUNT(*) AS n FROM experiments WHERE stage >= 2 AND fields_json LIKE ?",
            (f'%"{field_id}"%',),
        )
        return int(rows[0]["n"]) if rows else 0

    def field_budget_left(self, row: Mapping[str, Any]) -> bool:
        cap = self.config.max_followups_per_field
        return all(self.followup_count(f) < cap for f in row.get("fields") or [])

    def is_crowded(self, row: Mapping[str, Any]) -> bool:
        if row.get("origin") == "combo" or int(row.get("stage") or 1) >= 4:
            return False
        return any(self.store.kv_get(self._field_key("crowded", row, f)) for f in row.get("fields") or [])

    def wants_corr_probe(self, row: Mapping[str, Any]) -> bool:
        """First strong stage>=2 variant of a field gets an early PROD_CORRELATION probe."""
        fields = list(row.get("fields") or [])
        if row.get("status") != "done" or row.get("is_pass") or not fields or int(row.get("stage") or 1) < 2:
            return False
        if effective(row)[1] < self.config.thresholds.refine_stage_sharpe:
            return False
        return not self.store.kv_get(self._field_key("corr_probe", row, fields[0]))

    def mark_corr_probe(self, row: Mapping[str, Any]) -> None:
        for f in row.get("fields") or []:
            self.store.kv_set(self._field_key("corr_probe", row, f), int(row["id"]))

    def apply_correlation(self, row: Mapping[str, Any]) -> int:
        """Record SELF/PROD_CORRELATION per field; fields over either limit stop spending budget."""
        if row.get("origin") == "combo" or int(row.get("stage") or 1) >= 4:
            return 0
        checks = {c.get("name"): c for c in row.get("submit_checks") or []}
        fields = list(row.get("fields") or [])
        over = []
        for name in ("PROD_CORRELATION", "SELF_CORRELATION"):
            check = checks.get(name)
            if check is None or check.get("value") is None:
                continue
            value = float(check["value"])
            for f in fields:
                self.store.kv_set(self._field_key(name.lower(), row, f), value)
            if check.get("result") == "FAIL" or value > float(check.get("limit") or 0.7):
                over.append(f"{name} {value}")
        if over:
            skipped = 0
            for f in fields:
                self.store.kv_set(self._field_key("crowded", row, f), True)
                skipped += self.store.skip_pending_with_field(f, "crowded: " + ", ".join(over))
            return skipped
        prod = checks.get("PROD_CORRELATION")
        if prod is None or prod.get("value") is None:
            for f in fields:
                attempts_key = self._field_key("corr_probe_attempts", row, f)
                attempts = int(self.store.kv_get(attempts_key) or 0) + 1
                self.store.kv_set(attempts_key, attempts)
                if attempts < 3:
                    self.store.kv_set(self._field_key("corr_probe", row, f), None)
        return 0

    def reapply_correlations(self) -> int:
        """Apply stored PROD_CORRELATION results (e.g. checks recorded before pruning existed)."""
        skipped = 0
        for row in self.store.query(
            "SELECT * FROM experiments WHERE checked_at IS NOT NULL AND (prod_corr IS NOT NULL OR self_corr IS NOT NULL)"
        ):
            skipped += self.apply_correlation(row)
        return skipped

    def _dataset_category(self, dataset_id: str) -> str:
        info = self.catalog.dataset(dataset_id) if self.catalog is not None and hasattr(self.catalog, "dataset") else None
        category = (info or {}).get("category")
        return str(category.get("id") if isinstance(category, dict) else category or "")

    def reward(self, row: Mapping[str, Any]) -> float:
        if row.get("status") != "done":
            return 0.0
        if row.get("is_pass"):
            return 1.0
        _, sharpe, fitness = effective(row)
        t = self.config.thresholds
        if sharpe >= t.near_pass_sharpe and fitness >= t.near_pass_fitness:
            return 0.7
        if sharpe >= t.group_stage_sharpe:
            return 0.4
        if sharpe >= t.probe_expand_sharpe:
            return 0.2
        return 0.0

    def on_result(self, row: Mapping[str, Any]) -> int:
        if row.get("status") != "done" or row.get("sharpe") is None or self.is_crowded(row):
            return 0
        t = self.config.thresholds
        sign, sharpe, fitness = effective(row)
        settings = dict(row.get("settings") or {})
        fields = list(row.get("fields") or [])
        dataset_id = row.get("dataset_id")
        self.ensure_dataset_fields(dataset_id)
        stage = int(row.get("stage") or 1)
        origin = row.get("origin") or ""
        turnover = row.get("turnover")
        expr = str(row["expr"])
        signed = negate(expr) if sign < 0 else expr
        parent = int(row["id"])
        cap = self.config.max_children_per_parent
        budget_left = stage >= 4 or self.field_budget_left(row)
        added = 0

        if sign < 0 and sharpe >= t.group_stage_sharpe:
            flip = Candidate(signed, stage=stage, origin="flip", family=f"flip:{row.get('family') or '-'}", priority=URGENT + sharpe, fields=tuple(fields))
            added += self.enqueue([flip], base_settings=settings, dataset_id=dataset_id, parent_id=parent)

        if origin == "probe" and sharpe >= t.probe_expand_sharpe and fields:
            field_id = fields[0]
            key = f"expanded:{row.get('region')}:{field_id}"
            if not self.store.kv_get(key):
                self.store.kv_set(key, parent)
                added += self.enqueue(
                    expansion_candidates(field_id, self.field_types.get(field_id, "MATRIX"), sign=sign, priority=10.0 + 10.0 * sharpe),
                    base_settings=settings,
                    dataset_id=dataset_id,
                    parent_id=parent,
                    limit=self.config.max_expansions_per_field,
                )

        if not budget_left:
            return added

        if stage == 1 and sharpe >= t.group_stage_sharpe and fitness >= t.group_stage_fitness and (turnover or 0.0) <= t.max_turnover:
            added += self.enqueue(
                group_candidates(signed, fields=fields, priority=50.0 + 10.0 * sharpe),
                base_settings=settings,
                dataset_id=dataset_id,
                parent_id=parent,
                limit=cap,
            )

        depth = int((row.get("meta") or {}).get("refine_depth") or 0)
        if stage <= 4 and depth < MAX_REFINE_DEPTH and sharpe >= t.refine_stage_sharpe and not row.get("is_pass"):
            fails = [f for f in (row.get("fail_names") or "").split(",") if f]
            refined = [
                replace(c, stage=max(c.stage, stage), origin="combo" if stage >= 4 else c.origin, meta={**dict(c.meta), "refine_depth": depth + 1})
                for c in refine_candidates(signed, fails, turnover=turnover, settings=settings, fields=fields, priority=URGENT + sharpe)
            ]
            added += self.enqueue(
                refined,
                base_settings=settings,
                dataset_id=dataset_id,
                parent_id=parent,
                limit=cap,
                max_operators=COMBO_MAX_OPERATORS if stage >= 4 else None,
            )
        return added

    def replay(self, *, since_id: int = 0) -> int:
        """Re-derive follow-ups for finished experiments, e.g. after threshold changes."""
        added = 0
        for row in self.store.done_rows(since_id=since_id):
            added += self.on_result(row)
        return added

    def enqueue_combos(self, *, min_sharpe: float | None = None, top_k: int = 12, max_new: int = 30) -> int:
        """Pair strong signals from different datasets, crowded ones included: rank(A) + w * rank(B)."""
        min_sharpe = self.config.thresholds.combo_min_sharpe if min_sharpe is None else min_sharpe
        rows = self.store.query(
            "SELECT * FROM experiments WHERE status = 'done' AND stage IN (1, 2, 3) AND ABS(sharpe) >= ? "
            "ORDER BY ABS(sharpe) DESC LIMIT ?",
            (min_sharpe, top_k * 8),
        )
        strong: list[tuple[str, dict[str, Any]]] = []
        seen_fields: set[str] = set()
        for row in rows:
            sign, sharpe, fitness = effective(row)
            if sharpe < min_sharpe or (row.get("turnover") or 0.0) > self.config.thresholds.max_turnover:
                continue
            fields = tuple(row.get("fields") or [])
            if not fields or fields[0] in seen_fields:
                continue
            seen_fields.add(fields[0])
            strong.append((negate(row["expr"]) if sign < 0 else row["expr"], row))
            if len(strong) >= top_k:
                break
        added = 0
        for i, (primary, prow) in enumerate(strong):
            for secondary, srow in strong[i + 1 :]:
                if prow.get("region") != srow.get("region") or prow.get("dataset_id") == srow.get("dataset_id"):
                    continue
                strength = min(effective(prow)[1], effective(srow)[1])
                added += self.enqueue(
                    combo_candidates(primary, secondary, fields=tuple(prow.get("fields") or []) + tuple(srow.get("fields") or []), priority=URGENT + strength),
                    base_settings=prow.get("settings") or self.base_settings(),
                    dataset_id=prow.get("dataset_id"),
                    parent_id=int(prow["id"]),
                    max_operators=COMBO_MAX_OPERATORS,
                )
                if added >= max_new:
                    return added
        return added
