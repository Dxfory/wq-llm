"""Optional LLM research: field annotations, hypothesis templates, and repairs."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .fastexpr import ParseError, identifiers, negate, parse, substitute, to_source
from .llm import (
    LLMError,
    build_field_annotation_messages,
    build_hypothesis_messages,
    build_repair_messages,
    extract_json,
    parse_field_annotations,
    parse_hypotheses,
    parse_repairs,
)
from .pipeline import URGENT, Pipeline, effective
from .store import NON_BLOCKING_CHECKS, ExperimentStore
from .templates import Candidate
from .typesys import signature_names

logger = logging.getLogger(__name__)

_SLOT_NAME = re.compile(r"^[A-Z][0-9]*$")
_SLUG = re.compile(r"[^a-z0-9]+")
_FIELD_TYPES = frozenset({"MATRIX", "VECTOR", "GROUP"})
_CAP_UNITS = frozenset({"currency_amount", "count", "volume"})
_CONTEXT_FIELDS = 40
_LEADERBOARD = 10
_FAILURES = 8
_TEMPLATE_RULES = (
    "Templates use slot X only. Use 2-6 operators and windows 20-252. "
    "Prefer winsorize(ts_backfill(X, 120), std=4) preprocessing for sparse data. "
    "VECTOR fields need vec_avg or vec_sum."
)
_MULTI_SLOT = "multi-slot templates are not supported"


def _is_blocking(check: Mapping[str, Any]) -> bool:
    result = check.get("result")
    if result == "FAIL":
        return True
    return result == "ERROR" and check.get("name") not in NON_BLOCKING_CHECKS


def _category(dataset: Mapping[str, Any]) -> str:
    category = dataset.get("category")
    if isinstance(category, dict):
        raw = category.get("id")
        if raw is None:
            raw = category.get("name")
        return raw if isinstance(raw, str) else ""
    return category if isinstance(category, str) else ""


def _slug(name: str) -> str:
    slug = _SLUG.sub("_", name.strip().lower()).strip("_")
    return slug[:80] or "template"


def _items(data: Any, key: str, marker: str) -> list[Any]:
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        return []
    for name, value in data.items():
        if isinstance(name, str) and name.lower() == key and isinstance(value, list):
            return value
    marker_value = data.get(marker)
    if isinstance(marker_value, str) and marker_value.strip():
        return [data]
    return []


def _slot_types(raw: Any) -> dict[str, list[str]]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[str, list[str]] = {}
    for name, spec in raw.items():
        if not isinstance(name, str) or _SLOT_NAME.fullmatch(name.strip()) is None or not isinstance(spec, dict):
            continue
        values = spec.get("types")
        if isinstance(values, str):
            values = [values]
        types: list[str] = []
        if isinstance(values, list):
            for item in values:
                if not isinstance(item, str):
                    continue
                token = item.strip().upper()
                if token in _FIELD_TYPES and token not in types:
                    types.append(token)
        parsed[name.strip()] = types
    return parsed


def _template_slot_types(text: str) -> dict[str, dict[str, list[str]]]:
    try:
        data = extract_json(text)
    except LLMError:
        return {}
    index: dict[str, dict[str, list[str]]] = {}
    for raw in _items(data, "hypotheses", "template"):
        if not isinstance(raw, dict):
            continue
        template = raw.get("template")
        if not isinstance(template, str):
            continue
        template = template.strip()
        if not template or template in index:
            continue
        index[template] = _slot_types(raw.get("slots"))
    return index


def _failing_checks(checks: Any) -> list[dict[str, Any]]:
    if not isinstance(checks, list):
        return []
    found: list[dict[str, Any]] = []
    for check in checks:
        if not isinstance(check, dict) or not _is_blocking(check):
            continue
        found.append({"name": check.get("name"), "value": check.get("value"), "limit": check.get("limit")})
    return found


def _signed(sign: int, value: Any) -> Any:
    if sign >= 0 or value is None or isinstance(value, bool):
        return value
    try:
        return -float(value)
    except (TypeError, ValueError):
        return value


ANNOTATION_EFFORT = "medium"


def chat_with_effort(llm: Any, messages: list[dict[str, Any]], effort: str | None = None) -> str:
    """Per-call reasoning effort for backends that support it (the grok CLI); others ignore it."""
    if effort:
        try:
            return llm.chat(messages, json_mode=True, effort=effort)
        except TypeError:
            pass
    return llm.chat(messages, json_mode=True)


def _field_id(field: Mapping[str, Any]) -> str:
    raw = field.get("id")
    if isinstance(raw, str):
        return raw.strip()
    return ""


def _swallow(exc: BaseException) -> None:
    if isinstance(exc, AssertionError):
        raise exc


class LLMResearcher:
    def __init__(
        self,
        llm: Any,
        store: ExperimentStore,
        pipeline: Pipeline,
        catalog: Any,
        *,
        cache_dir: Path,
        max_repairs_per_hour: int = 30,
        max_template_fields: int = 25,
        annotation_chunk: int = 60,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.llm = llm
        self.store = store
        self.pipeline = pipeline
        self.catalog = catalog
        self.cache_dir = Path(cache_dir)
        self.max_repairs_per_hour = max_repairs_per_hour
        self.max_template_fields = max_template_fields
        self.annotation_chunk = annotation_chunk
        self._clock = clock
        self._lock = threading.RLock()
        self._repair_lock = threading.Lock()
        self._repair_times: deque[float] = deque()

    @property
    def enabled(self) -> bool:
        return bool(self.llm.is_configured())

    def annotations(self, dataset_id: str) -> dict[str, dict[str, Any]]:
        with self._lock:
            try:
                return self._annotations(dataset_id)
            except Exception as exc:
                _swallow(exc)
                logger.warning("annotations failed for %s: %s", dataset_id, exc)
                return {}

    def signal_fields(self, dataset_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        try:
            return self._signal_fields(dataset_id, self.annotations(dataset_id), limit)
        except Exception as exc:
            _swallow(exc)
            logger.warning("signal fields failed for %s: %s", dataset_id, exc)
            return []

    def normalized_probes(self, dataset_id: str) -> list[Candidate]:
        try:
            annotated = self.annotations(dataset_id)
            probes: list[Candidate] = []
            for field in self.catalog.usable_fields(dataset_id):
                if not isinstance(field, dict):
                    continue
                fid = _field_id(field)
                if not fid or str(field.get("type") or "").upper() != "MATRIX":
                    continue
                ann = annotated.get(fid)
                if not isinstance(ann, dict):
                    continue
                if ann.get("unit") not in _CAP_UNITS or ann.get("normalizer") != "cap":
                    continue
                probes.append(
                    Candidate(
                        expr=f"rank(winsorize(ts_backfill({fid} / cap, 120), std=4))",
                        stage=1,
                        origin="llm_norm",
                        family="llm:normalized_by_cap",
                        fields=(fid,),
                    )
                )
            return probes
        except Exception as exc:
            _swallow(exc)
            logger.warning("normalized probes failed for %s: %s", dataset_id, exc)
            return []

    def propose_templates(self, dataset_id: str) -> int:
        if not self.enabled:
            return 0
        with self._lock:
            try:
                return self._propose(dataset_id)
            except Exception as exc:
                _swallow(exc)
                logger.warning("template proposal failed for %s: %s", dataset_id, exc)
                return 0

    def wants_repair(self, row: Mapping[str, Any]) -> bool:
        try:
            if row.get("status") != "done" or row.get("is_pass") or row.get("id") is None:
                return False
            _sign, sharpe, _fitness = effective(row)
            if sharpe < self.pipeline.config.thresholds.refine_stage_sharpe:
                return False
            if int(row.get("stage") or 1) < 2:
                return False
            return not self.store.kv_get(f"llm_repaired:{row['id']}")
        except Exception as exc:
            _swallow(exc)
            logger.warning("wants_repair failed: %s", exc)
            return False

    def repair(self, row: Mapping[str, Any]) -> int:
        if not self.enabled:
            return 0
        exp_id = row.get("id")
        if exp_id is None:
            return 0
        try:
            experiment, sharpe = self._repair_experiment(row)
        except Exception as exc:
            _swallow(exc)
            logger.warning("LLM repair failed for experiment %s: %s", exp_id, exc)
            return 0
        if experiment is None:
            return 0
        key = f"llm_repaired:{exp_id}"
        with self._repair_lock:
            try:
                if self.store.kv_get(key):
                    return 0
                if not self._consume_repair_slot():
                    return 0
                self.store.kv_set(key, True)
            except Exception as exc:
                _swallow(exc)
                logger.warning("LLM repair failed for experiment %s: %s", exp_id, exc)
                return 0
        try:
            text = self.llm.chat(build_repair_messages(experiment), json_mode=True)
            accepted, _rejected = parse_repairs(text, self._validate_expr)
            return self._enqueue_repairs(row, accepted, sharpe)
        except Exception as exc:
            _swallow(exc)
            logger.warning("LLM repair failed for experiment %s: %s", exp_id, exc)
            return 0

    def _annotations(self, dataset_id: str) -> dict[str, dict[str, Any]]:
        path = self.cache_dir / "annotations" / f"{dataset_id}.json"
        cached = self._read_cache(path)
        if cached is not None:
            return cached
        if not self.enabled:
            return {}
        dataset = self.catalog.dataset(dataset_id) or {"id": dataset_id}
        if not isinstance(dataset, dict):
            dataset = {"id": dataset_id}
        fields = [field for field in self.catalog.usable_fields(dataset_id) if isinstance(field, dict)]
        chunk_size = self.annotation_chunk if self.annotation_chunk > 0 else len(fields) or 1
        merged: dict[str, dict[str, Any]] = {}
        failed = False
        for start in range(0, len(fields), chunk_size):
            parsed = self._annotate_chunk(dataset_id, dataset, fields[start : start + chunk_size])
            if parsed is None:
                failed = True
                break
            merged.update(parsed)
        if merged and not failed:
            self._write_cache(path, merged)
        return merged

    def _annotate_chunk(
        self,
        dataset_id: str,
        dataset: Mapping[str, Any],
        chunk: Sequence[Mapping[str, Any]],
    ) -> dict[str, dict[str, Any]] | None:
        known = {_field_id(field) for field in chunk}
        known.discard("")
        try:
            text = chat_with_effort(self.llm, build_field_annotation_messages(dict(dataset), list(chunk)), ANNOTATION_EFFORT)
            return parse_field_annotations(text, known)
        except Exception as exc:
            _swallow(exc)
            logger.warning("field annotation failed for %s: %s", dataset_id, exc)
            return None

    def _read_cache(self, path: Path) -> dict[str, dict[str, Any]] | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("annotation cache %s is unreadable: %s", path, exc)
            return None
        if not isinstance(data, dict):
            logger.warning("annotation cache %s is not an object", path)
            return None
        return data

    def _write_cache(self, path: Path, payload: Mapping[str, Any]) -> None:
        tmp_name: str | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".ann-", suffix=".tmp", dir=path.parent)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
                handle.write("\n")
            os.replace(tmp_name, path)
            tmp_name = None
        except Exception as exc:
            _swallow(exc)
            logger.warning("could not write annotation cache %s: %s", path, exc)
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def _signal_fields(
        self,
        dataset_id: str,
        annotated: Mapping[str, Any],
        limit: int | None,
    ) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for field in self.catalog.usable_fields(dataset_id):
            if not isinstance(field, dict):
                continue
            fid = _field_id(field)
            if not fid:
                continue
            ann = annotated.get(fid)
            if ann is not None and (not isinstance(ann, dict) or not ann.get("signal_candidate")):
                continue
            kept.append(field)
        if limit is None:
            return kept
        if limit <= 0:
            return []
        return kept[:limit]

    def _propose(self, dataset_id: str) -> int:
        fields = [field for field in self.catalog.usable_fields(dataset_id) if isinstance(field, dict)]
        self.pipeline.register_fields(
            {fid: str(field.get("type")) for field in fields if (fid := _field_id(field)) and field.get("type")}
        )
        annotated = self.annotations(dataset_id)
        signals = self._signal_fields(dataset_id, annotated, None)
        context = self._hypothesis_context(dataset_id, annotated, signals)
        slot_types: dict[str, dict[str, list[str]]] = {}

        def validate_template(template: str) -> tuple[bool, str]:
            return self._validate_template(template, slot_types.get(template.strip(), {}), signals)

        try:
            text = self.llm.chat(build_hypothesis_messages(context), json_mode=True)
            slot_types.update(_template_slot_types(text))
            accepted, rejected = parse_hypotheses(text, validate_template)
        except LLMError as exc:
            logger.warning("template proposal failed for %s: %s", dataset_id, exc)
            return 0
        except Exception as exc:
            _swallow(exc)
            logger.warning("template proposal failed for %s: %s", dataset_id, exc)
            return 0
        kept: list[dict[str, Any]] = []
        final_rejected = list(rejected)
        candidates: list[Candidate] = []
        for hypothesis in accepted:
            slots = hypothesis.get("slots") or {}
            if set(slots) != {"X"}:
                final_rejected.append(
                    {
                        "name": hypothesis.get("name") or "",
                        "rationale": hypothesis.get("rationale") or "",
                        "template": hypothesis.get("template") or "",
                        "slots": slots,
                        "expected_sign": hypothesis.get("expected_sign") or "unknown",
                        "settings": hypothesis.get("settings") or {},
                        "reason": _MULTI_SLOT,
                    }
                )
                continue
            kept.append(hypothesis)
            candidates.extend(self._expand_hypothesis(hypothesis, signals, annotated))
        enqueued = 0
        if candidates:
            enqueued = self.pipeline.enqueue(
                candidates,
                base_settings=self.pipeline.base_settings(),
                dataset_id=dataset_id,
            )
        self.store.kv_set(
            f"llm_hypotheses:{dataset_id}",
            {
                "accepted": [{"name": item.get("name") or "", "template": item.get("template") or ""} for item in kept],
                "rejected": [
                    {
                        "name": item.get("name") or "",
                        "template": item.get("template") or "",
                        "reason": item.get("reason") or "",
                    }
                    for item in final_rejected
                ],
                "enqueued": enqueued,
            },
        )
        return enqueued

    def _hypothesis_context(
        self,
        dataset_id: str,
        annotated: Mapping[str, Any],
        signals: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        settings = self.pipeline.config.base_settings
        raw = self.catalog.dataset(dataset_id) or {"id": dataset_id}
        if not isinstance(raw, dict):
            raw = {"id": dataset_id}
        description = raw.get("description") if isinstance(raw.get("description"), str) else ""
        name = raw.get("name") if isinstance(raw.get("name"), str) else ""
        dataset_key = raw.get("id") if isinstance(raw.get("id"), str) and raw.get("id") else dataset_id
        context_fields: list[dict[str, Any]] = []
        for field in signals:
            fid = _field_id(field)
            ann = annotated.get(fid)
            if not isinstance(ann, dict):
                continue
            context_fields.append(
                {
                    "id": fid,
                    "type": field.get("type"),
                    "coverage": field.get("coverage"),
                    "concept": ann.get("concept"),
                    "unit": ann.get("unit"),
                    "update_frequency": ann.get("update_frequency"),
                    "direction": ann.get("direction"),
                }
            )
            if len(context_fields) >= _CONTEXT_FIELDS:
                break
        return {
            "region": settings.region,
            "universe": settings.universe,
            "delay": settings.delay,
            "dataset": {
                "id": dataset_key,
                "name": name,
                "description": description[:500],
                "category": _category(raw),
            },
            "fields": context_fields,
            "leaderboard": self._leaderboard(dataset_id),
            "failures": self._failure_names(dataset_id),
            "operators": sorted(signature_names()),
            "rules": _TEMPLATE_RULES,
        }

    def _leaderboard(self, dataset_id: str) -> list[dict[str, Any]]:
        rows = self.store.query(
            "SELECT expr, sharpe, fitness, turnover FROM experiments "
            "WHERE status = 'done' AND dataset_id = ? AND sharpe IS NOT NULL "
            "ORDER BY ABS(sharpe) DESC, id ASC LIMIT ?",
            (dataset_id, _LEADERBOARD),
        )
        return [
            {
                "expr": row.get("expr"),
                "sharpe": row.get("sharpe"),
                "fitness": row.get("fitness"),
                "turnover": row.get("turnover"),
            }
            for row in rows
        ]

    def _failure_names(self, dataset_id: str) -> list[str]:
        rows = self.store.query(
            "SELECT checks_json FROM experiments WHERE status = 'done' AND dataset_id = ?",
            (dataset_id,),
        )
        counts: Counter[str] = Counter()
        for row in rows:
            seen: set[str] = set()
            for check in row.get("checks") or []:
                if not isinstance(check, dict) or not _is_blocking(check):
                    continue
                name = check.get("name")
                if isinstance(name, str) and name and name not in seen:
                    seen.add(name)
                    counts[name] += 1
        return sorted(counts, key=lambda name: (-counts[name], name))[:_FAILURES]

    def _validate_template(
        self,
        template: str,
        slot_types: Mapping[str, Sequence[str]],
        signals: Sequence[Mapping[str, Any]],
    ) -> tuple[bool, str]:
        try:
            node = parse(template)
        except ParseError as exc:
            return False, f"parse error: {exc}"
        mapping: dict[str, str] = {}
        try:
            for name in identifiers(node):
                if _SLOT_NAME.fullmatch(name) is None:
                    continue
                representative = self._representative(slot_types.get(name, ()), signals)
                if representative is None:
                    return False, "no representative field"
                mapping[name] = representative
            expr = to_source(substitute(node, mapping))
        except Exception as exc:
            _swallow(exc)
            return False, str(exc)
        result = self.pipeline.validator.validate(expr)
        return bool(result.ok), "; ".join(result.errors)

    def _representative(self, slot_types: Sequence[str], signals: Sequence[Mapping[str, Any]]) -> str | None:
        types = {str(item).upper() for item in slot_types}
        if "VECTOR" in types:
            found = _first_of_type(signals, "VECTOR")
            if found:
                return found
        return _first_of_type(signals, "MATRIX")

    def _expand_hypothesis(
        self,
        hypothesis: Mapping[str, Any],
        signals: Sequence[Mapping[str, Any]],
        annotated: Mapping[str, Any],
    ) -> list[Candidate]:
        template = str(hypothesis.get("template") or "")
        slot = (hypothesis.get("slots") or {}).get("X") or {}
        types = {str(item).upper() for item in (slot.get("types") or ["MATRIX"])} or {"MATRIX"}
        units = {str(item).lower() for item in (slot.get("units") or []) if isinstance(item, str)}
        overrides = dict(hypothesis.get("settings") or {})
        family = f"llm:{_slug(str(hypothesis.get('name') or ''))}"
        candidates: list[Candidate] = []
        for field in signals:
            fid = _field_id(field)
            if not fid or str(field.get("type") or "").upper() not in types:
                continue
            ann = annotated.get(fid)
            if units and isinstance(ann, dict) and ann.get("unit") and str(ann.get("unit")).lower() not in units:
                continue
            try:
                expr = to_source(substitute(template, {"X": fid}))
            except Exception as exc:
                _swallow(exc)
                logger.warning("could not expand template %s on %s: %s", template, fid, exc)
                continue
            candidates.append(
                Candidate(
                    expr=expr,
                    stage=1,
                    origin="llm",
                    family=family,
                    priority=40.0,
                    fields=(fid,),
                    settings_overrides=dict(overrides),
                )
            )
            if len(candidates) >= self.max_template_fields:
                break
        return candidates

    def _validate_expr(self, expr: str) -> tuple[bool, str]:
        try:
            result = self.pipeline.validator.validate(expr)
        except Exception as exc:
            _swallow(exc)
            return False, str(exc)
        return bool(result.ok), "; ".join(result.errors)

    def _repair_experiment(self, row: Mapping[str, Any]) -> tuple[dict[str, Any] | None, float]:
        expr = row.get("expr")
        if not isinstance(expr, str) or not expr.strip():
            return None, 0.0
        sign, sharpe, fitness = effective(row)
        signed = negate(expr) if sign < 0 else expr
        experiment = {
            "expr": signed,
            "settings": row.get("settings") or {},
            "stats": {
                "sharpe": sharpe,
                "fitness": fitness,
                "turnover": row.get("turnover"),
                "returns": _signed(sign, row.get("returns")),
                "drawdown": row.get("drawdown"),
                "margin": row.get("margin"),
            },
            "failing_checks": _failing_checks(row.get("checks")),
        }
        return experiment, sharpe

    def _enqueue_repairs(self, row: Mapping[str, Any], accepted: Sequence[Mapping[str, Any]], sharpe: float) -> int:
        raw_fields = row.get("fields") or ()
        fields = tuple(str(item) for item in raw_fields)
        candidates = [
            Candidate(
                expr=str(item.get("expr") or ""),
                stage=3,
                origin="llm_repair",
                family="llm_repair",
                priority=URGENT + sharpe,
                fields=fields,
                settings_overrides=dict(item.get("settings") or {}),
            )
            for item in accepted
            if item.get("expr")
        ]
        if not candidates:
            return 0
        parent = row.get("id")
        return self.pipeline.enqueue(
            candidates,
            base_settings=row.get("settings") or {},
            dataset_id=row.get("dataset_id"),
            parent_id=int(parent) if parent is not None else None,
        )

    def _consume_repair_slot(self) -> bool:
        now = float(self._clock())
        cutoff = now - 3600.0
        while self._repair_times and self._repair_times[0] <= cutoff:
            self._repair_times.popleft()
        if len(self._repair_times) >= self.max_repairs_per_hour:
            return False
        self._repair_times.append(now)
        return True


def _first_of_type(signals: Sequence[Mapping[str, Any]], type_name: str) -> str | None:
    for field in signals:
        if str(field.get("type") or "").upper() != type_name:
            continue
        fid = _field_id(field)
        if fid:
            return fid
    return None


__all__ = ["LLMResearcher"]
