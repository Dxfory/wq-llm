"""Optional OpenAI-compatible LLM assistant for BRAIN alpha mining."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import requests

_SLOT_NAME = re.compile(r"^[A-Z][0-9]*$")
_UNITS: tuple[str, ...] = (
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
)
_UPDATE_FREQUENCIES: tuple[str, ...] = (
    "daily",
    "weekly",
    "monthly",
    "quarterly",
    "annual",
    "irregular",
    "unknown",
)
_NORMALIZERS: tuple[str, ...] = ("cap", "assets", "sales", "close", "none")
_DIRECTIONS: tuple[str, ...] = ("positive", "negative", "unknown")
_FIELD_TYPES: tuple[str, ...] = ("MATRIX", "VECTOR", "GROUP")
_NEUTRALIZATIONS: tuple[str, ...] = (
    "NONE",
    "MARKET",
    "SECTOR",
    "INDUSTRY",
    "SUBINDUSTRY",
    "STATISTICAL",
    "CROWDING",
    "FAST",
    "SLOW",
    "SLOW_AND_FAST",
    "REVERSION_AND_MOMENTUM",
)
_UNIT_SET = frozenset(_UNITS)
_FREQUENCY_SET = frozenset(_UPDATE_FREQUENCIES)
_NORMALIZER_SET = frozenset(_NORMALIZERS)
_DIRECTION_SET = frozenset(_DIRECTIONS)
_FIELD_TYPE_SET = frozenset(_FIELD_TYPES)
_NEUTRALIZATION_SET = frozenset(_NEUTRALIZATIONS)
_TRUE_STRINGS = frozenset({"1", "true", "yes", "y"})

DEFAULT_PLAYBOOK = (
    "HIGH_TURNOVER or LOW_FITNESS with high turnover: longer windows, "
    "ts_mean/ts_decay_linear smoothing, higher decay, trade_when gating.\n"
    "CONCENTRATED_WEIGHT: ts_backfill, rank/winsorize, group_rank.\n"
    "LOW_SUB_UNIVERSE_SHARPE: group_rank by subindustry/sector, size buckets via "
    'bucket(group_rank(cap, sector), range="0.1,1,0.1"), avoid small-cap-only signals.\n'
    "LOW_2Y_SHARPE: recent-regime robustness, different windows.\n"
    "LOW_SHARPE with good turnover: combine with an orthogonal secondary signal at small weight "
    "(e.g. + 0.1 * rank(...)).\n"
    "PROD_CORRELATION or SELF_CORRELATION high: change dataset/field family or transformation, "
    "avoid crowded price-volume and valuation patterns.\n"
    "LOW_TURNOVER: shorter windows.\n"
    "General: keep 2-8 operators, never use unknown operators, no lookahead."
)

_FIELD_SYSTEM = (
    "You annotate WorldQuant BRAIN data fields. Return one JSON object and nothing else: "
    '{"fields":[{"id":"","concept":"","unit":"","update_frequency":"",'
    '"signal_candidate":false,"normalizer":"","direction":"","notes":""}]}. '
    f"unit is one of: {', '.join(_UNITS)}. "
    f"update_frequency is one of: {', '.join(_UPDATE_FREQUENCIES)}. "
    "normalizer is what to divide a raw amount by to make it comparable across stocks, "
    f"one of: {', '.join(_NORMALIZERS)}. "
    "direction is the expected sign of future returns for higher values, "
    f"one of: {', '.join(_DIRECTIONS)}. "
    "signal_candidate is false for dates, identifiers, currency codes, categorical labels, "
    "and fiscal-period markers. "
    "concept and notes are short. Use only the given field ids. "
    "Each field has id, description, type (MATRIX, VECTOR, or GROUP), and coverage."
)

_HYPOTHESIS_SYSTEM = (
    "You propose FASTEXPR hypothesis templates for WorldQuant BRAIN. Return one JSON object "
    "and nothing else: "
    '{"hypotheses":[{"name":"","rationale":"","template":"ts_rank(winsorize(ts_backfill(X, 120), std=4), 66)",'
    '"slots":{"X":{"units":["ratio"],"types":["MATRIX"]}},'
    '"expected_sign":"positive","settings":{"neutralization":"SUBINDUSTRY","decay":6,"truncation":0.08}}]}. '
    "Templates are FASTEXPR. Slot identifiers are uppercase X, Y, Z (optionally X1, X2). "
    "Slots are replaced by concrete field ids of the matching unit/type. "
    "Windows for quarterly data should be 60-252 days. "
    "ts_backfill + winsorize preprocessing is recommended for sparse fundamentals. "
    "Templates must be 2-6 operators, use only the allowed operators, and must not look ahead. "
    f"expected_sign is one of: {', '.join(_DIRECTIONS)}. "
    f"settings.neutralization is one of: {', '.join(_NEUTRALIZATIONS)}. "
    "decay is an integer from 0 to 20. truncation is a float from 0.01 to 0.2."
)

_REPAIR_PREFIX = (
    "You repair near-miss WorldQuant BRAIN alphas. Return one JSON object and nothing else: "
    '{"repairs":[{"expr":"","settings":{"neutralization":"SUBINDUSTRY","decay":6,"truncation":0.08},"reason":""}]}. '
    "Propose at most 5 repairs. Each expr is a full FASTEXPR expression. "
    f"settings.neutralization is one of: {', '.join(_NEUTRALIZATIONS)}. "
    "decay is an integer from 0 to 20. truncation is a float from 0.01 to 0.2. "
    "Omit invalid settings. Apply this playbook:\n"
)


class LLMError(RuntimeError):
    """The LLM request failed or its response could not be used."""


def _env_text(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    text = raw.strip()
    return text or None


def _env_timeout(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    if value <= 0 or value != value or value == float("inf"):
        return default
    return value


def _configured_text(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _mask_secret(value: str | None) -> str | None:
    if value is None:
        return None
    if value == "":
        return ""
    return "***"


@dataclass
class LLMConfig:
    base_url: str | None
    api_key: str | None
    model: str | None
    timeout: float = 60.0
    max_retries: int = 3
    temperature: float = 0.3

    @classmethod
    def from_env(cls) -> LLMConfig:
        return cls(
            base_url=_env_text("WQ_LLM_BASE_URL"),
            api_key=_env_text("WQ_LLM_API_KEY"),
            model=_env_text("WQ_LLM_MODEL"),
            timeout=_env_timeout("WQ_LLM_TIMEOUT", 60.0),
        )

    def __repr__(self) -> str:
        return (
            "LLMConfig("
            f"base_url={self.base_url!r}, "
            f"api_key={_mask_secret(self.api_key)!r}, "
            f"model={self.model!r}, "
            f"timeout={self.timeout!r}, "
            f"max_retries={self.max_retries!r}, "
            f"temperature={self.temperature!r})"
        )


def _retry_budget(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 3
    return max(0, value)


def _status_code(response: Any) -> int | None:
    raw = getattr(response, "status_code", None)
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        status = int(raw)
    except (TypeError, ValueError):
        return None
    return status


def _header(headers: Any, name: str) -> Any:
    if not headers:
        return None
    value = None
    getter = getattr(headers, "get", None)
    if callable(getter):
        value = getter(name)
        if value is None:
            value = getter(name.lower())
    if value is None:
        items = getattr(headers, "items", None)
        if callable(items):
            for key, item in items():
                if str(key).lower() == name.lower():
                    value = item
                    break
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _parse_retry_after(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (value != value or value == float("inf")):
            return None
        return float(value) if value >= 0 else None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        seconds = None
    else:
        if seconds >= 0 and seconds != float("inf"):
            return seconds
        return None
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError, OSError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    try:
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _backoff(attempt: int, retry_after: Any) -> float:
    honored = _parse_retry_after(retry_after)
    if honored is not None:
        return honored
    exponent = min(max(attempt, 0), 10)
    return min(60.0, float(2 ** exponent))


def _message_content(response: Any) -> str:
    try:
        payload = response.json()
    except Exception as exc:
        raise LLMError("LLM response is not JSON") from exc
    if not isinstance(payload, dict):
        raise LLMError("LLM response missing message content")
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("LLM response missing message content") from exc
    if not isinstance(content, str):
        raise LLMError("LLM response missing message content")
    return content


class LLMClient:
    def __init__(
        self,
        config: LLMConfig,
        session: Any = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config
        self._session = session if session is not None else requests.Session()
        self._sleep = sleep if sleep is not None else time.sleep

    def is_configured(self) -> bool:
        cfg = self.config
        return all(_configured_text(value) is not None for value in (cfg.base_url, cfg.api_key, cfg.model))

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int = 2000,
        json_mode: bool = True,
    ) -> str:
        if not self.is_configured():
            raise LLMError("LLM is not configured")
        cfg = self.config
        base_url = _configured_text(cfg.base_url) or ""
        api_key = _configured_text(cfg.api_key) or ""
        model = _configured_text(cfg.model) or ""
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": cfg.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        retries = _retry_budget(cfg.max_retries)
        last_status: int | None = None
        for attempt in range(retries + 1):
            try:
                response = self._session.post(url, headers=headers, json=body, timeout=cfg.timeout)
            except requests.RequestException as exc:
                if attempt >= retries:
                    self._raise_transport(exc, api_key)
                self._sleep(_backoff(attempt, None))
                continue
            status = _status_code(response)
            if status is not None and 200 <= status < 300:
                return _message_content(response)
            last_status = status
            retryable = status == 429 or (status is not None and 500 <= status <= 599)
            if retryable and attempt < retries:
                self._sleep(_backoff(attempt, _header(getattr(response, "headers", None), "Retry-After")))
                continue
            if status is None:
                raise LLMError("LLM request failed")
            raise LLMError(f"LLM request failed with HTTP {status}")
        if last_status is None:
            raise LLMError("LLM request failed")
        raise LLMError(f"LLM request failed with HTTP {last_status}")

    def _raise_transport(self, exc: Exception, api_key: str) -> None:
        detail = str(exc)
        if api_key and api_key in detail:
            raise LLMError(f"LLM request failed: {type(exc).__name__}") from None
        message = f"LLM request failed: {type(exc).__name__}"
        if detail:
            message = f"{message}: {detail}"
        raise LLMError(message) from exc


def _find_json(text: str) -> Any:
    cleaned = text.strip().lstrip("\ufeff").strip()
    if not cleaned:
        return None
    decoded: Any = None
    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError:
        decoded = None
    else:
        if isinstance(decoded, (dict, list)):
            return decoded
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char not in "{[":
            continue
        try:
            found, _end = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(found, (dict, list)):
            return found
    if isinstance(decoded, str):
        return decoded
    return None


def extract_json(text: str) -> Any:
    if not isinstance(text, str):
        raise LLMError("LLM response is not text")
    current: Any = text
    for _ in range(3):
        if not isinstance(current, str):
            break
        found = _find_json(current)
        if isinstance(found, (dict, list)):
            return found
        if isinstance(found, str) and found != current:
            current = found
            continue
        break
    raise LLMError("no JSON object or array found")


def _messages(system: str, payload: dict[str, Any]) -> list[dict[str, str]]:
    user = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _pick(data: Any, keys: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    return {key: data.get(key) for key in keys}


def build_field_annotation_messages(dataset: dict[str, Any], fields: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = [_pick(field, ("id", "description", "type", "coverage")) for field in fields if isinstance(field, dict)]
    return _messages(_FIELD_SYSTEM, {"dataset": _pick(dataset, ("id", "name", "description", "category")), "fields": rows})


def build_hypothesis_messages(context: dict[str, Any]) -> list[dict[str, str]]:
    ctx = context if isinstance(context, dict) else {}
    payload = {
        key: ctx.get(key)
        for key in (
            "region",
            "universe",
            "delay",
            "dataset",
            "fields",
            "leaderboard",
            "failures",
            "operators",
            "rules",
        )
    }
    return _messages(_HYPOTHESIS_SYSTEM, payload)


def build_repair_messages(experiment: dict[str, Any], playbook: str = DEFAULT_PLAYBOOK) -> list[dict[str, str]]:
    exp = experiment if isinstance(experiment, dict) else {}
    payload = {
        "expr": exp.get("expr"),
        "settings": exp.get("settings"),
        "stats": exp.get("stats"),
        "failing_checks": exp.get("failing_checks"),
        "yearly": exp.get("yearly"),
    }
    system = _REPAIR_PREFIX + (playbook if isinstance(playbook, str) else DEFAULT_PLAYBOOK)
    return _messages(system, payload)


def _clip(value: Any, limit: int = 200) -> str:
    if not isinstance(value, str):
        return ""
    if len(value) <= limit:
        return value
    return value[:limit]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value != value:
            return False
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_STRINGS
    return False


def _enum(value: Any, allowed: frozenset[str], default: str) -> str:
    if not isinstance(value, str):
        return default
    token = value.strip().lower()
    return token if token in allowed else default


def _text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")) or not value.is_integer():
            return None
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        if number != number or number in (float("inf"), float("-inf")) or not number.is_integer():
            return None
        return int(number)
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _sanitize_settings(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, Any] = {}
    neutralization = raw.get("neutralization")
    if isinstance(neutralization, str):
        token = neutralization.strip().upper()
        if token in _NEUTRALIZATION_SET:
            cleaned["neutralization"] = token
    decay = _as_int(raw.get("decay"))
    if decay is not None and 0 <= decay <= 20:
        cleaned["decay"] = decay
    truncation = _as_float(raw.get("truncation"))
    if truncation is not None and 0.01 <= truncation <= 0.2:
        cleaned["truncation"] = truncation
    return cleaned


def _lookup_list(data: Any, key: str, marker: str) -> list[Any]:
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        return []
    for existing, value in data.items():
        if isinstance(existing, str) and existing.lower() == key and isinstance(value, list):
            return value
    marker_value = data.get(marker)
    if isinstance(marker_value, str) and marker_value.strip():
        return [data]
    return []


def _limit(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _string_list(value: Any, *, transform: Callable[[str], str], allowed: frozenset[str]) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    found: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        token = transform(item.strip())
        if token in allowed and token not in found:
            found.append(token)
    return found


def _normalize_slots(raw: Any) -> dict[str, dict[str, list[str]]]:
    if not isinstance(raw, dict):
        return {}
    slots: dict[str, dict[str, list[str]]] = {}
    for name, spec in raw.items():
        if not isinstance(name, str) or _SLOT_NAME.fullmatch(name.strip()) is None:
            continue
        if not isinstance(spec, dict):
            continue
        key = name.strip()
        slots[key] = {
            "units": _string_list(spec.get("units"), transform=str.lower, allowed=_UNIT_SET),
            "types": _string_list(spec.get("types"), transform=str.upper, allowed=_FIELD_TYPE_SET),
        }
    return slots


def _blank_hypothesis(reason: str) -> dict[str, Any]:
    return {
        "name": "",
        "rationale": "",
        "template": "",
        "slots": {},
        "expected_sign": "unknown",
        "settings": {},
        "reason": reason,
    }


def _hypothesis_record(raw: dict[str, Any], template: str) -> dict[str, Any]:
    return {
        "name": _text(raw.get("name")),
        "rationale": _text(raw.get("rationale")),
        "template": template,
        "slots": _normalize_slots(raw.get("slots")),
        "expected_sign": _enum(raw.get("expected_sign"), _DIRECTION_SET, "unknown"),
        "settings": _sanitize_settings(raw.get("settings")),
    }


def _validator_reason(result: Any) -> tuple[bool, str]:
    if isinstance(result, str) or not isinstance(result, Sequence) or len(result) != 2:
        return False, "invalid validator result"
    ok, reason = result
    if ok:
        return True, ""
    text = "" if reason is None else str(reason).strip()
    return False, text or "rejected by validator"


def parse_field_annotations(text: str, known_field_ids: set[str]) -> dict[str, dict[str, Any]]:
    data = extract_json(text)
    known = set(known_field_ids)
    annotations: dict[str, dict[str, Any]] = {}
    for raw in _lookup_list(data, "fields", "id"):
        if not isinstance(raw, dict):
            continue
        field_id = raw.get("id")
        if not isinstance(field_id, str):
            continue
        field_id = field_id.strip()
        if not field_id or field_id not in known or field_id in annotations:
            continue
        annotations[field_id] = {
            "id": field_id,
            "concept": _clip(raw.get("concept")),
            "unit": _enum(raw.get("unit"), _UNIT_SET, "other"),
            "update_frequency": _enum(raw.get("update_frequency"), _FREQUENCY_SET, "unknown"),
            "signal_candidate": _as_bool(raw.get("signal_candidate")),
            "normalizer": _enum(raw.get("normalizer"), _NORMALIZER_SET, "none"),
            "direction": _enum(raw.get("direction"), _DIRECTION_SET, "unknown"),
            "notes": _clip(raw.get("notes")),
        }
    return annotations


def parse_hypotheses(
    text: str,
    validate_template: Callable[[str], tuple[bool, str]],
    *,
    max_items: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = extract_json(text)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in _lookup_list(data, "hypotheses", "template")[: _limit(max_items)]:
        if not isinstance(raw, dict):
            rejected.append(_blank_hypothesis("malformed hypothesis"))
            continue
        template = _text(raw.get("template"))
        if not template:
            rejected.append(_blank_hypothesis("missing template"))
            continue
        record = _hypothesis_record(raw, template)
        if template in seen:
            rejected.append({**record, "reason": "duplicate template"})
            continue
        seen.add(template)
        ok, reason = _validator_reason(validate_template(template))
        if not ok:
            rejected.append({**record, "reason": reason})
            continue
        accepted.append(record)
    return accepted, rejected


def _blank_repair(reason: str) -> dict[str, Any]:
    return {"expr": "", "settings": {}, "reason": reason}


def parse_repairs(
    text: str,
    validate_expr: Callable[[str], tuple[bool, str]],
    *,
    max_items: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = extract_json(text)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in _lookup_list(data, "repairs", "expr")[: _limit(max_items)]:
        if not isinstance(raw, dict):
            rejected.append(_blank_repair("malformed repair"))
            continue
        expr = _text(raw.get("expr"))
        settings = _sanitize_settings(raw.get("settings"))
        if not expr:
            rejected.append(_blank_repair("missing expr"))
            continue
        if expr in seen:
            rejected.append({"expr": expr, "settings": settings, "reason": "duplicate expr"})
            continue
        seen.add(expr)
        ok, reason = _validator_reason(validate_expr(expr))
        if not ok:
            rejected.append({"expr": expr, "settings": settings, "reason": reason})
            continue
        accepted.append({"expr": expr, "settings": settings, "reason": _text(raw.get("reason"))})
    return accepted, rejected


__all__ = [
    "DEFAULT_PLAYBOOK",
    "LLMClient",
    "LLMConfig",
    "LLMError",
    "build_field_annotation_messages",
    "build_hypothesis_messages",
    "build_repair_messages",
    "extract_json",
    "parse_field_annotations",
    "parse_hypotheses",
    "parse_repairs",
]
