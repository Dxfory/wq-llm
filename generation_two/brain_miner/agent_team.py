"""Multi-agent LLM research team for BRAIN alpha mining.

Public entry points are safe to call from worker threads. LLM and parse
failures are logged and return an empty result instead of raising.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .fastexpr import (
    Binary,
    Call,
    ParseError,
    identifiers,
    negate,
    operator_count,
    parse,
    substitute,
    to_source,
)
from .llm import DEFAULT_PLAYBOOK, LLMError, extract_json
from .llm_research import LLMResearcher
from .pipeline import COMBO_MAX_OPERATORS, URGENT, Pipeline, effective
from .store import NON_BLOCKING_CHECKS, ExperimentStore
from .templates import Candidate
from .typesys import ExpressionValidator, signature_names

logger = logging.getLogger(__name__)

PLATFORM_RULES = (
    "PLATFORM_RULES:\n"
    "- USA delay-1 submission needs IS Sharpe >= 1.58, Fitness >= 1.0 "
    "(Fitness = Sharpe*sqrt(|returns|/max(turnover,0.125))), 2-year Sharpe >= 1.58, "
    "IS ladder Sharpe, sub-universe (large-cap) Sharpe, turnover 1%-70%, no concentrated weight; "
    "then SELF_CORRELATION < 0.7 vs the account's submitted alphas "
    "(or Sharpe >= 1.1x the correlated alpha) and PROD_CORRELATION < 0.7 vs the platform production pool.\n"
    "- Famous anomalies alone fail PROD_CORRELATION (measured 0.77–0.92): analyst forecast dispersion, "
    "financial distress/insolvency, low idiosyncratic volatility, broad insider buy/sell ratios, "
    "option customer order imbalance, institutional holdings concentration, transcript readability, "
    "plain value/reversal/momentum/news sentiment.\n"
    "- The account's submitted alphas are fundamental6-style ts_rank/ts_scale/ts_zscore of balance-sheet "
    "items with ts_backfill+winsorize and group_rank by sector/size bucket, unsystematic-risk "
    "(idiosyncratic volatility) signals, F-score style scores. New ideas must be different.\n"
    "- Units: BRAIN rejects comparing a unit-bearing field (e.g. returns) with a bare constant; "
    "use ranks (e.g. ts_rank(abs(returns), 60) > 0.9).\n"
    "- Structures that pass IS checks here: winsorize(ts_backfill(X, 120), std=4) -> "
    "ts_rank/ts_zscore 120–252 -> group_rank/group_neutralize by industry/sector/size bucket "
    'densify(bucket(group_rank(cap, sector), range="0,1,0.1")); low turnover 5–15%. '
    "VECTOR fields need vec_avg/vec_sum/vec_count/vec_stddev. "
    "Max 8 operators for new templates; windows 5–252; slot identifier X (single slot)."
)

_STATS_KEY = "agent_stats"
_MEMO_SECTIONS = ("What works", "Crowded / avoid", "Next experiments", "Parameter insights")
_SLOT = re.compile(r"^[A-Z][0-9]*$")
_SLUG = re.compile(r"[^a-z0-9]+")
_NEUTRALIZATIONS = frozenset(
    {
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
    }
)
_FIELD_TYPES = frozenset({"MATRIX", "VECTOR", "GROUP"})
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
_MAX_HYPOTHESES = 12
_MAX_TEMPLATE_FIELDS = 25
_MAX_TRANSFERS = 8
_MAX_BLENDS = 8
_MAX_MUTATIONS = 8
_MAX_REPAIRS = 6
_MAX_OPERATORS = 8
_APPROVE_SCORE = 5.0

_HYPOTHESIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "rationale": {"type": "string"},
                    "template": {"type": "string"},
                    "expected_sign": {"type": "string"},
                    "slot_types": {"type": "array", "items": {"type": "string"}},
                    "slot_units": {"type": "array", "items": {"type": "string"}},
                    "settings": {"type": "object"},
                },
                "required": ["name", "rationale", "template", "expected_sign"],
            },
        }
    },
    "required": ["hypotheses"],
}
_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "template": {"type": "string"},
                    "score": {"type": "number"},
                    "verdict": {"type": "string"},
                    "reasons": {"type": "string"},
                    "risks": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["score", "verdict"],
            },
        }
    },
    "required": ["reviews"],
}
_EVOLVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "transfers": {"type": "array"},
        "blends": {"type": "array"},
        "mutations": {"type": "array"},
    },
    "required": ["transfers", "blends", "mutations"],
}
_REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"repairs": {"type": "array"}},
    "required": ["repairs"],
}
_MEMO_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"memo": {"type": "string"}},
    "required": ["memo"],
}

_RESEARCHER_TASK = (
    "You are the Researcher. Propose 8 to 12 new FASTEXPR hypotheses for this dataset. "
    "Return one JSON object and nothing else: "
    '{"hypotheses":[{"name":"","rationale":"","template":"","expected_sign":"positive",'
    '"slot_types":["MATRIX"],"slot_units":["ratio"],'
    '"settings":{"neutralization":"INDUSTRY","decay":6,"truncation":0.08}}]}. '
    "Each template uses slot X only, at most 8 operators, and windows from 5 to 252. "
    "Give an economic mechanism that is not a famous crowded anomaly and not a restatement "
    "of the submitted themes. Prefer winsorize(ts_backfill(X, 120), std=4) then "
    "ts_rank or ts_zscore over 120-252, then group_rank or group_neutralize. "
    "expected_sign is positive, negative, or unknown."
)
_CRITIC_TASK = (
    "You are the Critic. Score every hypothesis before any simulation is spent. "
    "Return one JSON object and nothing else: "
    '{"reviews":[{"name":"","template":"","score":0,"verdict":"approve","reasons":"","risks":[]}]}. '
    "Score 0-10. Approve only scores >= 5. Judge novelty against the crowded fields and "
    "submitted themes, economic sense, expected turnover, coverage, and unit/type validity. "
    "Reject famous anomalies, unit mismatches, and ideas too close to submitted alphas."
)
_EVOLUTION_TASK = (
    "You are the Evolution agent. Reuse what already works. Return one JSON object and nothing else: "
    '{"transfers":[{"template":"","target_dataset":"","fields":[],"rationale":"","settings":{}}],'
    '"blends":[{"a_expr":"","b_expr":"","weight":0.1,"rationale":""}],'
    '"mutations":[{"expr":"","settings":{},"rationale":""}]}. '
    "Transfers substitute slot X on the target dataset. Blends are weak rank combinations of two "
    "existing expressions. Mutations are small edits of expressions that already have signal. "
    "Do not repeat crowded fields or famous anomalies."
)
_RESCUE_TASK = (
    "You are the Rescue agent. Propose at most 6 FASTEXPR repairs for one near-miss alpha. "
    "Return one JSON object and nothing else: "
    '{"repairs":[{"expr":"","settings":{"neutralization":"INDUSTRY","decay":6,"truncation":0.08},"rationale":""}]}. '
    "The user payload goal is the repair target. Keep the economic idea, fix the failing checks, "
    "and do not repeat children that were already tried. "
    "self_corr_peers are the submitted alphas it correlates with; target_sharpe is the Sharpe that "
    "passes SELF_CORRELATION despite that correlation."
)
_MEMO_TASK = (
    "You are the Memo agent. Write a research memo of at most 4000 characters. "
    'Return one JSON object {"memo":"...markdown..."} and nothing else. '
    "Use these exact section headings: What works; Crowded / avoid; Next experiments; Parameter insights. "
    "Base every claim on the counts, crowded list, notable results, and the previous memo."
)

# Researcher, evolution and rescue use the backend default effort (xhigh under `start`).
# The critic gates every research batch and the memo is a summary, so both trade depth for latency.
CRITIC_EFFORT = "high"
MEMO_EFFORT = "medium"
_PEER_KEYS = ("id", "name", "correlation", "sharpe", "fitness", "turnover")


def _swallow(exc: BaseException) -> None:
    if isinstance(exc, AssertionError):
        raise exc


def _empty_result(name: str) -> Any:
    if name == "critic":
        return []
    if name == "memo":
        return ""
    return 0


def _text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _clip(value: Any, limit: int = 200) -> str:
    text = _text(value)
    if len(text) <= limit:
        return text
    return text[:limit]


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            number = float(raw)
        except ValueError:
            return None
    else:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _clamp_score(value: Any) -> float | None:
    number = _as_float(value)
    if number is None:
        return None
    return max(0.0, min(10.0, number))


def _score_out(score: float) -> int | float:
    if float(score).is_integer():
        return int(score)
    return float(score)


def _slug(name: str) -> str:
    slug = _SLUG.sub("_", name.strip().lower()).strip("_")
    return slug[:80] or "template"


def _field_id(field: Mapping[str, Any]) -> str:
    return _text(field.get("id"))


def _json_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _object_list(data: Any, key: str, marker: str) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if not isinstance(data, dict):
        return []
    for name, value in data.items():
        if isinstance(name, str) and name.lower() == key.lower() and isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    if isinstance(data.get(marker), str) and _text(data.get(marker)):
        return [data]
    return []


def _string_list(value: Any, *, transform: Callable[[str], str], allowed: frozenset[str] | None = None) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    found: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        token = transform(item.strip())
        if not token or token in found:
            continue
        if allowed is not None and token not in allowed:
            continue
        found.append(token)
    return found


def _sanitize_settings(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, Any] = {}
    neutralization = raw.get("neutralization")
    if isinstance(neutralization, str) and neutralization.strip().upper() in _NEUTRALIZATIONS:
        cleaned["neutralization"] = neutralization.strip().upper()
    decay = _as_int(raw.get("decay"))
    if decay is not None and 0 <= decay <= 20:
        cleaned["decay"] = decay
    truncation = _as_float(raw.get("truncation"))
    if truncation is not None and 0.01 <= truncation <= 0.2:
        cleaned["truncation"] = truncation
    return cleaned


def _reasons(value: Any) -> str:
    if isinstance(value, str):
        return _clip(value, 500)
    if isinstance(value, list):
        parts = [_text(item) for item in value if _text(item)]
        return _clip("; ".join(parts), 500)
    return ""


def _risks(value: Any) -> list[str]:
    if isinstance(value, str) and value.strip():
        return [_clip(value, 300)]
    if not isinstance(value, list):
        return []
    found: list[str] = []
    for item in value[:8]:
        text = _clip(item, 300)
        if text:
            found.append(text)
    return found


def _signed(sign: int, value: Any) -> Any:
    if sign >= 0 or value is None or isinstance(value, bool):
        return value
    try:
        return -float(value)
    except (TypeError, ValueError):
        return value


def _check_template(template: str) -> tuple[Any, str]:
    if not template:
        return None, "missing template"
    if len(template) > 500:
        return None, "template too long"
    if "OPERATOR" in template or "DATA_FIELD" in template:
        return None, "placeholder"
    try:
        node = parse(template)
    except ParseError as exc:
        return None, f"parse error: {exc}"
    slots = {name for name in identifiers(node) if _SLOT.fullmatch(name)}
    if slots != {"X"}:
        return None, "single slot X is required"
    if operator_count(node) > _MAX_OPERATORS:
        return None, "too many operators"
    return node, ""


def _is_blocking_check(check: Mapping[str, Any]) -> bool:
    result = str(check.get("result") or "").upper()
    name = str(check.get("name") or "")
    if result == "FAIL":
        return True
    if result == "ERROR" and name not in NON_BLOCKING_CHECKS:
        return True
    if result == "WARNING" and (name.startswith("LOW_") or name.startswith("HIGH_") or name == "IS_LADDER_SHARPE"):
        return True
    return False


def _failing_checks(checks: Any) -> list[dict[str, Any]]:
    if not isinstance(checks, list):
        return []
    found: list[dict[str, Any]] = []
    for check in checks:
        if not isinstance(check, Mapping) or not _is_blocking_check(check):
            continue
        found.append(
            {
                "name": check.get("name"),
                "result": str(check.get("result") or "").upper(),
                "value": check.get("value"),
                "limit": check.get("limit"),
            }
        )
        if len(found) >= 20:
            break
    return found


def _self_corr_peers(meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = meta.get("self_corr_peers")
    if not isinstance(raw, list):
        return []
    return [{key: item.get(key) for key in _PEER_KEYS} for item in raw[:5] if isinstance(item, Mapping)]


def _self_corr_goal(
    peers: Sequence[Mapping[str, Any]], sharpe: float, limit: float
) -> tuple[str, float | None]:
    blocking: list[tuple[float, float, Mapping[str, Any]]] = []
    for peer in peers:
        corr = _as_float(peer.get("correlation"))
        peer_sharpe = _as_float(peer.get("sharpe"))
        if corr is not None and peer_sharpe is not None and corr >= limit and peer_sharpe > 0:
            blocking.append((peer_sharpe, corr, peer))
    if not blocking:
        return (
            "SELF_CORRELATION failed: the target is Sharpe >= 1.1x the correlated alpha, "
            "or decorrelation from the account's submitted alphas.",
            None,
        )
    peer_sharpe, corr, peer = max(blocking, key=lambda item: item[0])
    # Round up so the stated target really is >= 1.1x.
    target = math.ceil(round(1.1 * peer_sharpe * 100, 6)) / 100
    label = _clip(peer.get("name"), 60) or _clip(peer.get("id"), 60) or "(unnamed)"
    return (
        f"SELF_CORRELATION failed: correlation {corr:.2f} with submitted alpha {label} "
        f"(Sharpe {peer_sharpe:.2f}); this alpha has Sharpe {sharpe:.2f}. "
        f"Reach Sharpe >= {target:.2f} (1.1x that alpha) while keeping Fitness >= 1.0, "
        f"or decorrelate below {limit:.2f} from every alpha in self_corr_peers.",
        target,
    )


def _is_blend(expr: str) -> bool:
    try:
        node = parse(expr)
    except ParseError:
        return False

    def rankish(side: Any) -> bool:
        if isinstance(side, Call) and side.name.lower() == "rank":
            return True
        if isinstance(side, Binary) and side.op == "*":
            return (isinstance(side.left, Call) and side.left.name.lower() == "rank") or (
                isinstance(side.right, Call) and side.right.name.lower() == "rank"
            )
        return False

    return isinstance(node, Binary) and node.op == "+" and rankish(node.left) and rankish(node.right)


def _format_weight(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text or "0"


def _weight(value: Any) -> float | None:
    if value is None:
        return 0.1
    number = _as_float(value)
    if number is None or number <= 0:
        return None
    return min(1.0, number)


def _messages(role: str, task: str, payload: Mapping[str, Any]) -> list[dict[str, str]]:
    system = f"ROLE: {role}\n{task}\n{PLATFORM_RULES}"
    if role == "RESCUE":
        system = f"{system}\n{DEFAULT_PLAYBOOK}"
    user = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _chat_json(
    backend: Any,
    messages: list[dict[str, str]],
    *,
    schema: dict[str, Any] | None,
    timeout: float | None = None,
    effort: str | None = None,
) -> str:
    extras: dict[str, Any] = {}
    if schema is not None:
        extras["json_schema"] = schema
    if timeout is not None:
        extras["timeout"] = timeout
    if effort is not None:
        extras["effort"] = effort
    # Backends differ in which keywords they accept; drop the least important one on each TypeError.
    for dropped in (None, "effort", "json_schema", "timeout"):
        if dropped is not None:
            if dropped not in extras:
                continue
            del extras[dropped]
            logger.debug("chat() rejected %s; retrying without it", dropped)
        try:
            return backend.chat(messages, json_mode=True, **extras)
        except TypeError:
            if not extras:
                raise
    return backend.chat(messages, json_mode=True)


def _category(raw: Mapping[str, Any]) -> str:
    category = raw.get("category")
    if isinstance(category, dict):
        value = category.get("id")
        if value is None:
            value = category.get("name")
        return value if isinstance(value, str) else ""
    return category if isinstance(category, str) else ""


def _bound_mapping(value: Any, limit: int = 6000) -> Any:
    if isinstance(value, Mapping):
        raw = json.dumps(value, ensure_ascii=False, default=str)
        if len(raw) <= limit:
            return dict(value)
        return {"truncated": True, "preview": raw[:limit]}
    return value


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".memo-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
        tmp_name = ""
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _finalize_memo(body: str) -> str:
    text = body.strip()
    missing = [header for header in _MEMO_SECTIONS if header not in text]
    if missing:
        extra = "".join(f"\n\n## {header}\n- none" for header in missing)
        text = f"{text}{extra}"
    if not text.endswith("\n"):
        text += "\n"
    if len(text) > 4000:
        text = text[:3999].rstrip() + "\n"
    return text


def _memo_body(text: str) -> str:
    data: Any = None
    try:
        data = extract_json(text)
    except LLMError:
        data = None
    body = ""
    if isinstance(data, dict):
        for key in ("memo", "markdown", "text", "content"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                body = value.strip()
                break
    if not body and any(header in text for header in _MEMO_SECTIONS):
        body = text.strip()
    if not body:
        raise LLMError("memo response unusable")
    return _finalize_memo(body)


class AgentTeam:
    """Researcher, critic, evolution, rescue, and memo agents over one LLM backend."""

    def __init__(
        self,
        backend: Any,
        store: ExperimentStore,
        pipeline: Pipeline,
        catalog: Any,
        researcher: LLMResearcher | None,
        *,
        memo_path: Path,
        max_candidates_per_call: int = 24,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.backend = backend
        self.store = store
        self.pipeline = pipeline
        self.catalog = catalog
        self.researcher = researcher
        self.memo_path = Path(memo_path)
        try:
            cap = int(max_candidates_per_call)
        except (TypeError, ValueError):
            cap = 24
        self.max_candidates_per_call = max(0, cap)
        self._clock = clock
        self._lock = threading.RLock()
        self._local = threading.local()

    @property
    def enabled(self) -> bool:
        try:
            return bool(self.backend.is_configured())
        except Exception as exc:
            _swallow(exc)
            logger.warning("LLM configuration check failed: %s", exc)
            return False

    def run_role(self, name: str, fn: Callable[..., Any], *args: Any) -> Any:
        try:
            with self._lock:
                return self._run_role(name, fn, *args)
        except Exception as exc:
            _swallow(exc)
            logger.warning("agent role %s failed: %s", name, exc)
            return _empty_result(name)

    def crowded_summary(self) -> dict[str, Any]:
        try:
            return self._crowded_summary()
        except Exception as exc:
            _swallow(exc)
            logger.warning("crowded summary failed: %s", exc)
            return {"crowded_fields": [], "prod_correlation": [], "self_correlation": [], "high_correlation_alphas": []}

    def leaderboard(self, limit: int, dataset_id: str | None = None) -> list[dict[str, Any]]:
        try:
            size = max(0, min(50, int(limit)))
            if size <= 0:
                return []
            if dataset_id:
                rows = self.store.query(
                    "SELECT expr, sharpe, fitness, turnover, fail_names, prod_corr, self_corr "
                    "FROM experiments WHERE status = 'done' AND dataset_id = ? "
                    "ORDER BY ABS(COALESCE(sharpe, 0)) DESC, id ASC LIMIT ?",
                    (dataset_id, size),
                )
            else:
                rows = self.store.query(
                    "SELECT expr, sharpe, fitness, turnover, fail_names, prod_corr, self_corr "
                    "FROM experiments WHERE status = 'done' "
                    "ORDER BY ABS(COALESCE(sharpe, 0)) DESC, id ASC LIMIT ?",
                    (size,),
                )
            keys = ("expr", "sharpe", "fitness", "turnover", "fail_names", "prod_corr", "self_corr")
            return [{key: row.get(key) for key in keys} for row in rows]
        except Exception as exc:
            _swallow(exc)
            logger.warning("leaderboard failed: %s", exc)
            return []

    def near_misses(self, limit: int) -> list[dict[str, Any]]:
        try:
            return [self._compact_row(row) for row in self._near_miss_rows(limit)]
        except Exception as exc:
            _swallow(exc)
            logger.warning("near misses failed: %s", exc)
            return []

    def memo_text(self) -> str:
        try:
            if not self.memo_path.is_file():
                return ""
            return self.memo_path.read_text(encoding="utf-8")[:4000]
        except OSError as exc:
            logger.warning("memo unreadable: %s", exc)
            return ""

    def submitted_themes(self) -> list[str]:
        try:
            raw = self.store.kv_get("submitted_alphas", [])
        except Exception as exc:
            _swallow(exc)
            logger.warning("submitted themes failed: %s", exc)
            return []
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list):
            return []
        themes: list[str] = []
        for item in raw:
            text = ""
            if isinstance(item, str):
                text = item.strip()
            elif isinstance(item, dict):
                expr = item.get("expr") if isinstance(item.get("expr"), str) else item.get("expression")
                text = expr.strip() if isinstance(expr, str) else ""
            if not text:
                continue
            themes.append(text[:240])
            if len(themes) >= 20:
                break
        return themes

    def research_dataset(self, dataset_id: str) -> int:
        try:
            with self._lock:
                if not self.enabled or not isinstance(dataset_id, str) or not dataset_id.strip():
                    return 0
                if self._ensure_researcher() is None:
                    logger.warning("research skipped for %s: researcher unavailable", dataset_id)
                    return 0
                result = self._run_role("researcher", self._research_dataset, dataset_id.strip())
                return int(result) if isinstance(result, int) and not isinstance(result, bool) else 0
        except Exception as exc:
            _swallow(exc)
            logger.warning("research_dataset failed: %s", exc)
            return 0

    def critique(self, hypotheses: Sequence[Mapping[str, Any]], context: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        items = [dict(item) for item in hypotheses if isinstance(item, Mapping)] if isinstance(hypotheses, Sequence) and not isinstance(hypotheses, (str, bytes)) else []
        ctx = dict(context) if isinstance(context, Mapping) else {}
        try:
            with self._lock:
                if not items:
                    return []
                result = self._run_role("critic", self._critique, items, ctx)
                return result if isinstance(result, list) else []
        except Exception as exc:
            _swallow(exc)
            logger.warning("critique failed: %s", exc)
            return self._approve_all(items)

    def evolve(self) -> int:
        try:
            with self._lock:
                if not self.enabled:
                    return 0
                result = self._run_role("evolution", self._evolve)
                return int(result) if isinstance(result, int) and not isinstance(result, bool) else 0
        except Exception as exc:
            _swallow(exc)
            logger.warning("evolve failed: %s", exc)
            return 0

    def rescue(self, row: Mapping[str, Any]) -> int:
        try:
            with self._lock:
                if not self.enabled or not isinstance(row, Mapping):
                    return 0
                result = self._run_role("rescue", self._rescue, row)
                return int(result) if isinstance(result, int) and not isinstance(result, bool) else 0
        except Exception as exc:
            _swallow(exc)
            logger.warning("rescue failed: %s", exc)
            return 0

    def wants_rescue(self, row: Mapping[str, Any]) -> bool:
        try:
            if not isinstance(row, Mapping) or row.get("status") != "done" or row.get("id") is None:
                return False
            if self.store.kv_get(f"rescued:{row['id']}"):
                return False
            if self._rescue_rounds(row) >= 2:
                return False
            _sign, sharpe, _fitness = effective(row)
            threshold = float(self.pipeline.config.thresholds.refine_stage_sharpe)
            if sharpe >= threshold and not row.get("is_pass"):
                return True
            if row.get("checked_at") and not row.get("submittable") and sharpe >= 1.4:
                return True
            return False
        except Exception as exc:
            _swallow(exc)
            logger.warning("wants_rescue failed: %s", exc)
            return False

    def update_memo(self) -> str:
        try:
            with self._lock:
                if not self.enabled:
                    return self.memo_text()
                result = self._run_role("memo", self._update_memo)
                return result if isinstance(result, str) else ""
        except Exception as exc:
            _swallow(exc)
            logger.warning("update_memo failed: %s", exc)
            return ""

    def _run_role(self, name: str, fn: Callable[..., Any], *args: Any) -> Any:
        previous = bool(getattr(self._local, "failed", False))
        self._local.failed = False
        started = float(self._clock())
        try:
            try:
                result = fn(*args)
            except Exception as exc:
                _swallow(exc)
                logger.warning("agent role %s failed: %s", name, exc)
                self._local.failed = True
                result = _empty_result(name)
            failed = bool(self._local.failed)
            enqueued = result if isinstance(result, int) and not isinstance(result, bool) else 0
            self._record_stats(name, failed=failed, enqueued=enqueued, started=started)
            return result
        finally:
            self._local.failed = previous

    def _record_stats(self, name: str, *, failed: bool, enqueued: int, started: float) -> None:
        try:
            elapsed = max(0.0, float(self._clock()) - float(started))
            stats = self.store.kv_get(_STATS_KEY) or {}
            if not isinstance(stats, dict):
                stats = {}
            role = stats.get(name)
            if not isinstance(role, dict):
                role = {"calls": 0, "failures": 0, "enqueued": 0, "seconds": 0.0}
            role["calls"] = int(role.get("calls") or 0) + 1
            role["failures"] = int(role.get("failures") or 0) + int(failed)
            role["enqueued"] = int(role.get("enqueued") or 0) + int(enqueued)
            role["seconds"] = float(role.get("seconds") or 0.0) + elapsed
            stats[name] = role
            self.store.kv_set(_STATS_KEY, stats)
        except Exception as exc:
            _swallow(exc)
            logger.warning("agent_stats update failed: %s", exc)

    def _chat(self, messages: list[dict[str, str]], schema: dict[str, Any], *, effort: str | None = None) -> str:
        return _chat_json(self.backend, messages, schema=schema, effort=effort)

    def _ensure_researcher(self) -> LLMResearcher | None:
        if self.researcher is not None:
            return self.researcher
        if self.catalog is None:
            return None
        try:
            self.researcher = LLMResearcher(
                self.backend,
                self.store,
                self.pipeline,
                self.catalog,
                cache_dir=self.memo_path.parent / "agent_cache",
                clock=self._clock,
            )
        except Exception as exc:
            _swallow(exc)
            logger.warning("could not build researcher: %s", exc)
            return None
        return self.researcher

    def _crowded_summary(self) -> dict[str, Any]:
        rows = self.store.query(
            "SELECT key, value FROM kv WHERE key LIKE ? OR key LIKE ? OR key LIKE ? ORDER BY key ASC LIMIT 120",
            ("crowded:%", "prod_correlation:%", "self_correlation:%"),
        )
        crowded: list[dict[str, Any]] = []
        prod: list[dict[str, Any]] = []
        self_corr: list[dict[str, Any]] = []
        for row in rows:
            key = str(row.get("key") or "")
            _kind, sep, rest = key.partition(":")
            if not sep:
                continue
            region, sep2, field = rest.partition(":")
            if not sep2:
                field = region
                region = ""
            entry = {"key": key, "region": region, "field": field, "value": _json_value(row.get("value"))}
            if key.startswith("crowded:"):
                crowded.append(entry)
            elif key.startswith("prod_correlation:"):
                prod.append(entry)
            elif key.startswith("self_correlation:"):
                self_corr.append(entry)
        highs = self.store.query(
            "SELECT expr, dataset_id, prod_corr, self_corr FROM experiments "
            "WHERE status = 'done' AND (prod_corr >= 0.7 OR self_corr >= 0.7) "
            "ORDER BY COALESCE(prod_corr, self_corr) DESC, id ASC LIMIT 20"
        )
        return {
            "crowded_fields": crowded[:40],
            "prod_correlation": prod[:40],
            "self_correlation": self_corr[:40],
            "high_correlation_alphas": [
                {
                    "expr": _clip(row.get("expr"), 180),
                    "dataset_id": row.get("dataset_id"),
                    "prod_corr": row.get("prod_corr"),
                    "self_corr": row.get("self_corr"),
                }
                for row in highs
            ],
        }

    def _near_miss_rows(self, limit: int) -> list[dict[str, Any]]:
        size = max(0, min(50, int(limit)))
        if size <= 0:
            return []
        rows = self.store.query(
            "SELECT * FROM experiments WHERE status = 'done' AND sharpe IS NOT NULL "
            "ORDER BY ABS(sharpe) DESC, id ASC LIMIT ?",
            (min(400, max(size * 8, size)),),
        )
        threshold = float(self.pipeline.config.thresholds.refine_stage_sharpe)
        found: list[dict[str, Any]] = []
        for row in rows:
            _sign, sharpe, _fitness = effective(row)
            if sharpe < threshold or row.get("submittable"):
                continue
            found.append(row)
            if len(found) >= size:
                break
        return found

    def _compact_row(self, row: Mapping[str, Any], *, clip: int = 800) -> dict[str, Any]:
        _sign, sharpe, fitness = effective(row)
        return {
            "id": row.get("id"),
            "expr": _clip(row.get("expr"), clip),
            "dataset_id": row.get("dataset_id"),
            "stage": row.get("stage"),
            "sharpe": row.get("sharpe"),
            "effective_sharpe": sharpe,
            "fitness": fitness,
            "turnover": row.get("turnover"),
            "fail_names": row.get("fail_names"),
            "prod_corr": row.get("prod_corr"),
            "self_corr": row.get("self_corr"),
            "is_pass": bool(row.get("is_pass")),
            "submittable": bool(row.get("submittable")),
        }

    def _dataset_card(self, dataset_id: str) -> dict[str, Any]:
        raw: Mapping[str, Any] = {}
        if self.catalog is not None and hasattr(self.catalog, "dataset"):
            try:
                found = self.catalog.dataset(dataset_id)
            except Exception as exc:
                _swallow(exc)
                logger.warning("dataset card failed for %s: %s", dataset_id, exc)
                found = None
            if isinstance(found, Mapping):
                raw = found
        description = raw.get("description") if isinstance(raw.get("description"), str) else ""
        name = raw.get("name") if isinstance(raw.get("name"), str) else ""
        dataset_key = raw.get("id") if isinstance(raw.get("id"), str) and raw.get("id") else dataset_id
        return {
            "id": dataset_key,
            "name": name,
            "description": description[:500],
            "category": _category(raw),
        }

    def _register_dataset(self, dataset_id: str) -> None:
        catalog = self.catalog
        getter = getattr(catalog, "field_types", None) if catalog is not None else None
        if not callable(getter) or not dataset_id:
            return
        try:
            types = getter([dataset_id])
        except Exception as exc:
            _swallow(exc)
            logger.warning("field types failed for %s: %s", dataset_id, exc)
            return
        if isinstance(types, Mapping) and types:
            self.pipeline.register_fields({str(key): str(value) for key, value in types.items() if key and value})

    def _signal_context(
        self, dataset_id: str, researcher: LLMResearcher
    ) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
        annotated = researcher.annotations(dataset_id)
        if not isinstance(annotated, dict):
            annotated = {}
        signals = [field for field in researcher.signal_fields(dataset_id) if isinstance(field, dict)]
        types = {fid: str(field.get("type")) for field in signals if (fid := _field_id(field)) and field.get("type")}
        if types:
            self.pipeline.register_fields(types)
        rows: list[dict[str, Any]] = []
        for field in signals:
            fid = _field_id(field)
            if not fid:
                continue
            ann = annotated.get(fid)
            if not isinstance(ann, dict):
                ann = {}
            rows.append(
                {
                    "id": fid,
                    "type": field.get("type"),
                    "coverage": field.get("coverage"),
                    "concept": _clip(ann.get("concept"), 120),
                    "unit": ann.get("unit"),
                    "update_frequency": ann.get("update_frequency"),
                    "direction": ann.get("direction"),
                }
            )
            if len(rows) >= 40:
                break
        return rows, annotated, signals

    def _parse_hypotheses(self, text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        data = extract_json(text)
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in _object_list(data, "hypotheses", "template")[:_MAX_HYPOTHESES]:
            template = _text(raw.get("template"))
            parsed, reason = _check_template(template)
            record = self._hypothesis_record(raw, template)
            if parsed is None:
                rejected.append({**record, "reason": reason, "score": None})
                continue
            if template in seen:
                rejected.append({**record, "reason": "duplicate template", "score": None})
                continue
            seen.add(template)
            accepted.append(record)
        return accepted, rejected

    def _hypothesis_record(self, raw: Mapping[str, Any], template: str) -> dict[str, Any]:
        slot_types = raw.get("slot_types")
        slot_units = raw.get("slot_units")
        slots = raw.get("slots")
        if isinstance(slots, dict) and isinstance(slots.get("X"), dict):
            spec = slots["X"]
            if not slot_types:
                slot_types = spec.get("types")
            if not slot_units:
                slot_units = spec.get("units")
        types = _string_list(slot_types, transform=str.upper, allowed=_FIELD_TYPES)
        units = _string_list(slot_units, transform=str.lower, allowed=_UNITS)
        sign = _text(raw.get("expected_sign")).lower()
        if sign not in {"positive", "negative", "unknown"}:
            sign = "unknown"
        return {
            "name": _clip(raw.get("name"), 120),
            "rationale": _clip(raw.get("rationale"), 400),
            "template": template,
            "expected_sign": sign,
            "slot_types": types or ["MATRIX"],
            "slot_units": units,
            "settings": _sanitize_settings(raw.get("settings")),
        }

    def _research_dataset(self, dataset_id: str) -> int:
        researcher = self.researcher
        if researcher is None:
            return 0
        fields, annotated, signals = self._signal_context(dataset_id, researcher)
        card = self._dataset_card(dataset_id)
        context = {
            "dataset": card,
            "fields": fields,
            "leaderboard": self.leaderboard(10, dataset_id),
            "crowded": self.crowded_summary(),
            "submitted_themes": self.submitted_themes(),
            "memo": self.memo_text(),
            "operators": sorted(signature_names()),
        }
        text = self._chat(_messages("RESEARCHER", _RESEARCHER_TASK, context), _HYPOTHESIS_SCHEMA)
        accepted, rejected = self._parse_hypotheses(text)
        reviews = self.critique(accepted, context) if accepted else []
        approved_summary: list[dict[str, Any]] = []
        enqueued = 0
        remaining = self.max_candidates_per_call
        for item in reviews:
            if item.get("verdict") != "approve":
                rejected.append(self._summary_item(item, _reasons(item.get("reasons")) or "critic reject"))
                continue
            if remaining <= 0:
                break
            candidates, reason = self._expand_hypothesis(item, signals, annotated)
            if not candidates:
                rejected.append(self._summary_item(item, reason or "no valid expansion"))
                continue
            added = self._enqueue(
                candidates,
                dataset_id=dataset_id,
                parent_id=None,
                base_settings=self.pipeline.base_settings(),
                max_operators=None,
                limit=remaining,
            )
            if added <= 0:
                rejected.append(self._summary_item(item, reason or "not inserted"))
                continue
            enqueued += added
            remaining -= added
            approved_summary.append(
                {
                    "name": item.get("name") or "",
                    "template": item.get("template") or "",
                    "score": item.get("score"),
                    "family": f"llm:{_slug(str(item.get('name') or ''))}",
                }
            )
        self.store.kv_set(
            f"agent_research:{dataset_id}",
            {
                "dataset_id": dataset_id,
                "enqueued": enqueued,
                "approved": approved_summary,
                "rejected": [
                    {
                        "name": item.get("name") or "",
                        "template": item.get("template") or "",
                        "reason": item.get("reason") or "",
                        "score": item.get("score"),
                    }
                    for item in rejected
                ],
            },
        )
        return enqueued

    def _summary_item(self, item: Mapping[str, Any], reason: str) -> dict[str, Any]:
        return {
            "name": item.get("name") or "",
            "template": item.get("template") or "",
            "reason": reason,
            "score": item.get("score"),
        }

    def _expand_hypothesis(
        self,
        hypothesis: Mapping[str, Any],
        signals: Sequence[Mapping[str, Any]],
        annotated: Mapping[str, Any],
    ) -> tuple[list[Candidate], str]:
        template = str(hypothesis.get("template") or "")
        types = {str(item).upper() for item in (hypothesis.get("slot_types") or ["MATRIX"])} or {"MATRIX"}
        units = {str(item).lower() for item in (hypothesis.get("slot_units") or []) if isinstance(item, str)}
        sign = hypothesis.get("expected_sign")
        settings = dict(hypothesis.get("settings") or {})
        score = float(hypothesis.get("score") or 0)
        family = f"llm:{_slug(str(hypothesis.get('name') or ''))}"
        priority = 40.0 + 5.0 * score
        candidates: list[Candidate] = []
        last_error = "no matching field"
        for field in signals:
            fid = _field_id(field)
            if not fid or str(field.get("type") or "").upper() not in types:
                continue
            ann = annotated.get(fid)
            if units and isinstance(ann, dict) and ann.get("unit") and str(ann.get("unit")).lower() not in units:
                continue
            try:
                expr = to_source(substitute(template, {"X": fid}))
                if sign == "negative":
                    expr = negate(expr)
            except Exception as exc:
                _swallow(exc)
                last_error = str(exc)
                continue
            result = self.pipeline.validator.validate(expr)
            if not result.ok:
                last_error = "; ".join(result.errors) or "rejected by validator"
                continue
            candidates.append(
                Candidate(
                    expr=result.canonical or expr,
                    stage=1,
                    origin="llm",
                    family=family,
                    priority=priority,
                    fields=(fid,),
                    settings_overrides=settings,
                )
            )
            if len(candidates) >= _MAX_TEMPLATE_FIELDS:
                break
        if not candidates:
            return [], last_error
        return candidates, ""

    def _critique(self, hypotheses: list[dict[str, Any]], context: Mapping[str, Any]) -> list[dict[str, Any]]:
        try:
            if not self.enabled:
                raise LLMError("LLM is not configured")
            payload = {
                "hypotheses": [self._prompt_hypothesis(item) for item in hypotheses],
                "context": _bound_mapping(context),
            }
            text = self._chat(_messages("CRITIC", _CRITIC_TASK, payload), _CRITIC_SCHEMA, effort=CRITIC_EFFORT)
            merged = self._merge_reviews(text, hypotheses)
            if merged is None:
                raise LLMError("critic response unusable")
            return merged
        except Exception as exc:
            _swallow(exc)
            logger.warning("critic failed: %s", exc)
            self._local.failed = True
            return self._approve_all(hypotheses)

    def _prompt_hypothesis(self, item: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "name": _clip(item.get("name"), 120),
            "rationale": _clip(item.get("rationale"), 400),
            "template": _text(item.get("template"))[:500],
            "expected_sign": _text(item.get("expected_sign")) or "unknown",
            "slot_types": list(item.get("slot_types") or [])[:6],
            "slot_units": list(item.get("slot_units") or [])[:8],
            "settings": dict(item.get("settings") or {}),
        }

    def _approve_all(self, hypotheses: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        approved: list[dict[str, Any]] = []
        for item in hypotheses:
            if not isinstance(item, Mapping):
                continue
            approved.append(
                {
                    **dict(item),
                    "score": 5,
                    "verdict": "approve",
                    "reasons": "critic unavailable",
                    "risks": [],
                }
            )
        return approved

    def _merge_reviews(self, text: str, hypotheses: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]] | None:
        data = extract_json(text)
        reviews = _object_list(data, "reviews", "score")
        if not reviews:
            return None
        by_name: dict[str, dict[str, Any]] = {}
        by_template: dict[str, dict[str, Any]] = {}
        for review in reviews:
            name = _text(review.get("name"))
            template = _text(review.get("template"))
            if name and name not in by_name:
                by_name[name] = review
            if template and template not in by_template:
                by_template[template] = review
        merged: list[dict[str, Any]] = []
        for index, hypothesis in enumerate(hypotheses):
            if not isinstance(hypothesis, Mapping):
                continue
            name = _text(hypothesis.get("name"))
            template = _text(hypothesis.get("template"))
            review = by_name.get(name) if name else None
            if review is None and template:
                review = by_template.get(template)
            if review is None and index < len(reviews):
                candidate = reviews[index]
                if not _text(candidate.get("name")) or _text(candidate.get("name")) == name:
                    review = candidate
            if review is None:
                merged.append({**dict(hypothesis), "score": 0, "verdict": "reject", "reasons": "not reviewed", "risks": []})
                continue
            merged.append(self._apply_review(hypothesis, review))
        return merged

    def _apply_review(self, hypothesis: Mapping[str, Any], review: Mapping[str, Any]) -> dict[str, Any]:
        verdict_raw = _text(review.get("verdict")).lower()
        score = _clamp_score(review.get("score"))
        if score is None:
            score = _APPROVE_SCORE if verdict_raw == "approve" else 0.0
        verdict = "approve" if score >= _APPROVE_SCORE else "reject"
        return {
            **dict(hypothesis),
            "score": _score_out(score),
            "verdict": verdict,
            "reasons": _reasons(review.get("reasons") if review.get("reasons") is not None else review.get("reason")),
            "risks": _risks(review.get("risks")),
        }

    def _evolve(self) -> int:
        near_rows = self._near_miss_rows(30)
        near_exprs = {str(row.get("expr") or "") for row in near_rows if row.get("expr")}
        payload = {
            "leaderboard": self.leaderboard(30),
            "near_misses": [self._compact_row(row, clip=400) for row in near_rows[:15]],
            "crowded": self.crowded_summary(),
            "memo": self.memo_text(),
            "submitted_themes": self.submitted_themes(),
            "datasets": self._dataset_briefs(),
        }
        text = self._chat(_messages("EVOLUTION", _EVOLUTION_TASK, payload), _EVOLVE_SCHEMA)
        data = extract_json(text)
        if not isinstance(data, dict):
            raise LLMError("evolution response is not an object")
        done = self._done_index()
        remaining = self.max_candidates_per_call
        dropped = 0
        counts = {"transfers": 0, "blends": 0, "mutations": 0}
        enqueued = 0

        for item in _object_list(data, "transfers", "template")[:_MAX_TRANSFERS]:
            if remaining <= 0:
                break
            candidates, skipped = self._transfer_candidates(item)
            dropped += skipped
            if not candidates:
                if skipped == 0:
                    dropped += 1
                continue
            dataset_id = _text(item.get("target_dataset") or item.get("dataset_id"))
            added = self._enqueue(
                candidates,
                dataset_id=dataset_id or None,
                parent_id=None,
                base_settings=self.pipeline.base_settings(),
                max_operators=None,
                limit=remaining,
            )
            counts["transfers"] += added
            enqueued += added
            remaining -= added

        for item in _object_list(data, "blends", "a_expr")[:_MAX_BLENDS]:
            if remaining <= 0:
                break
            built = self._blend_candidate(item, near_exprs, done)
            if built is None:
                dropped += 1
                continue
            candidate, parent = built
            added = self._enqueue(
                [candidate],
                dataset_id=parent.get("dataset_id") if parent else None,
                parent_id=int(parent["id"]) if parent and parent.get("id") is not None else None,
                base_settings=self._base_settings(parent),
                max_operators=COMBO_MAX_OPERATORS,
                limit=remaining,
            )
            counts["blends"] += added
            enqueued += added
            remaining -= added
            if added <= 0:
                dropped += 1

        for item in _object_list(data, "mutations", "expr")[:_MAX_MUTATIONS]:
            if remaining <= 0:
                break
            built = self._mutation_candidate(item, near_exprs, done)
            if built is None:
                dropped += 1
                continue
            candidate, parent = built
            added = self._enqueue(
                [candidate],
                dataset_id=parent.get("dataset_id") if parent else None,
                parent_id=int(parent["id"]) if parent and parent.get("id") is not None else None,
                base_settings=self._base_settings(parent),
                max_operators=None,
                limit=remaining,
            )
            counts["mutations"] += added
            enqueued += added
            remaining -= added
            if added <= 0:
                dropped += 1

        self.store.kv_set(
            "agent_evolve:last",
            {"enqueued": enqueued, "dropped": dropped, **counts},
        )
        return enqueued

    def _dataset_briefs(self) -> list[dict[str, Any]]:
        getter = getattr(self.catalog, "cached_dataset_ids", None) if self.catalog is not None else None
        ids: list[str] = []
        if callable(getter):
            try:
                ids = [str(item) for item in getter() if item]
            except Exception as exc:
                _swallow(exc)
                logger.warning("cached datasets failed: %s", exc)
                ids = []
        ids = sorted(set(ids))[:12]
        types: dict[str, str] = {}
        type_getter = getattr(self.catalog, "field_types", None) if self.catalog is not None else None
        if callable(type_getter) and ids:
            try:
                loaded = type_getter(ids)
                if isinstance(loaded, Mapping):
                    types = {str(key): str(value) for key, value in loaded.items()}
            except Exception as exc:
                _swallow(exc)
                logger.warning("cached field types failed: %s", exc)
        briefs: list[dict[str, Any]] = []
        for dataset_id in ids:
            fields: list[dict[str, Any]] = []
            for fid, ann in self._cached_annotations(dataset_id).items():
                if not isinstance(fid, str) or not isinstance(ann, dict) or ann.get("signal_candidate") is False:
                    continue
                fields.append(
                    {
                        "id": fid,
                        "type": types.get(fid) or ann.get("type"),
                        "unit": ann.get("unit"),
                        "concept": _clip(ann.get("concept"), 80),
                        "direction": ann.get("direction"),
                    }
                )
                if len(fields) >= 5:
                    break
            briefs.append({"id": dataset_id, "fields": fields})
        return briefs

    def _cached_annotations(self, dataset_id: str) -> dict[str, Any]:
        researcher = self.researcher
        cache_dir = getattr(researcher, "cache_dir", None) if researcher is not None else None
        if cache_dir is None:
            return {}
        path = Path(cache_dir) / "annotations" / f"{dataset_id}.json"
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("annotation cache %s unreadable: %s", path, exc)
            return {}
        return data if isinstance(data, dict) else {}

    def _done_index(self) -> list[dict[str, Any]]:
        return self.store.query(
            "SELECT id, expr, dataset_id, settings_json, fields_json, stage, sharpe, fitness, region "
            "FROM experiments WHERE status = 'done' ORDER BY id ASC LIMIT 400"
        )

    def _base_settings(self, parent: Mapping[str, Any] | None) -> dict[str, Any]:
        if parent is not None and isinstance(parent.get("settings"), dict) and parent.get("settings"):
            return dict(parent["settings"])
        return self.pipeline.base_settings()

    def _parent_fields(self, parent: Mapping[str, Any] | None) -> tuple[str, ...]:
        if parent is None or not isinstance(parent.get("fields"), list):
            return ()
        return tuple(str(item) for item in parent["fields"] if isinstance(item, str) and item)

    def _transfer_candidates(self, item: Mapping[str, Any]) -> tuple[list[Candidate], int]:
        template = _text(item.get("template"))
        dataset_id = _text(item.get("target_dataset") or item.get("dataset_id"))
        fields = item.get("fields")
        node, _reason = _check_template(template)
        if node is None or not dataset_id or not isinstance(fields, list):
            return [], 1
        self._register_dataset(dataset_id)
        settings = _sanitize_settings(item.get("settings"))
        sign = _text(item.get("expected_sign")).lower()
        candidates: list[Candidate] = []
        skipped = 0
        for field_id in fields:
            if not isinstance(field_id, str) or not field_id.strip():
                skipped += 1
                continue
            fid = field_id.strip()
            try:
                expr = to_source(substitute(node, {"X": fid}))
                if sign == "negative":
                    expr = negate(expr)
            except Exception as exc:
                _swallow(exc)
                skipped += 1
                continue
            result = self.pipeline.validator.validate(expr)
            if not result.ok:
                skipped += 1
                continue
            candidates.append(
                Candidate(
                    expr=result.canonical or expr,
                    stage=1,
                    origin="llm_evolve",
                    family="llm_evolve:transfer",
                    priority=60.0,
                    fields=(fid,),
                    settings_overrides=settings,
                )
            )
        return candidates, skipped

    def _blend_candidate(
        self,
        item: Mapping[str, Any],
        near_exprs: set[str],
        done: Sequence[Mapping[str, Any]],
    ) -> tuple[Candidate, dict[str, Any] | None] | None:
        left = _text(item.get("a_expr"))
        right = _text(item.get("b_expr"))
        weight = _weight(item.get("weight"))
        if not left or not right or weight is None:
            return None
        expr = f"rank({left}) + {_format_weight(weight)} * rank({right})"
        if len(expr) > 2000 or "OPERATOR" in expr or "DATA_FIELD" in expr:
            return None
        result = self._validate(expr, COMBO_MAX_OPERATORS)
        if result is None:
            return None
        parent = _match_expr(left, done) or _match_expr(right, done)
        fields = self._parent_fields(parent)
        other = _match_expr(right, done) if parent is not None else None
        if other is not None and other is not parent:
            fields = tuple(dict.fromkeys((*fields, *self._parent_fields(other))))
        priority = URGENT if _on_near_miss([left, right], near_exprs) else 60.0
        candidate = Candidate(
            expr=result.canonical or expr,
            stage=4,
            origin="llm_evolve",
            family="llm_evolve:blend",
            priority=priority,
            fields=fields,
            settings_overrides={},
        )
        return candidate, parent if isinstance(parent, dict) else None

    def _mutation_candidate(
        self,
        item: Mapping[str, Any],
        near_exprs: set[str],
        done: Sequence[Mapping[str, Any]],
    ) -> tuple[Candidate, dict[str, Any] | None] | None:
        expr = _text(item.get("expr"))
        if not expr or len(expr) > 2000 or "OPERATOR" in expr or "DATA_FIELD" in expr:
            return None
        result = self._validate(expr, None)
        if result is None:
            return None
        parent = _match_expr(expr, done)
        priority = URGENT if _on_near_miss([expr], near_exprs) else 60.0
        candidate = Candidate(
            expr=result.canonical or expr,
            stage=3,
            origin="llm_evolve",
            family="llm_evolve:mutation",
            priority=priority,
            fields=self._parent_fields(parent),
            settings_overrides=_sanitize_settings(item.get("settings")),
        )
        return candidate, parent if isinstance(parent, dict) else None

    def _validate(self, expr: str, max_operators: int | None) -> Any:
        validator = self.pipeline.validator
        if max_operators is not None:
            validator = ExpressionValidator(
                self.pipeline.field_types,
                max_lookback=self.pipeline.config.max_lookback,
                max_operators=max_operators,
            )
        try:
            result = validator.validate(expr)
        except Exception as exc:
            _swallow(exc)
            logger.warning("validation failed: %s", exc)
            return None
        if not result.ok:
            return None
        return result

    def _enqueue(
        self,
        candidates: Sequence[Candidate],
        *,
        dataset_id: str | None,
        parent_id: int | None,
        base_settings: Mapping[str, Any],
        max_operators: int | None,
        limit: int,
    ) -> int:
        if limit <= 0 or not candidates:
            return 0
        try:
            return int(
                self.pipeline.enqueue(
                    candidates,
                    base_settings=base_settings,
                    dataset_id=dataset_id,
                    parent_id=parent_id,
                    limit=limit,
                    max_operators=max_operators,
                )
            )
        except Exception as exc:
            _swallow(exc)
            logger.warning("enqueue failed: %s", exc)
            return 0

    def _rescue(self, row: Mapping[str, Any]) -> int:
        if not self.wants_rescue(row):
            return 0
        text = self._chat(_messages("RESCUE", _RESCUE_TASK, self._rescue_payload(row)), _REPAIR_SCHEMA)
        data = extract_json(text)
        repairs = _object_list(data, "repairs", "expr")[:_MAX_REPAIRS]
        plain, blends = self._rescue_candidates(row, repairs)
        parent = int(row["id"])
        dataset_id = row.get("dataset_id") if isinstance(row.get("dataset_id"), str) else None
        settings = row.get("settings") if isinstance(row.get("settings"), dict) else self.pipeline.base_settings()
        remaining = self.max_candidates_per_call
        enqueued = 0
        if plain and remaining > 0:
            added = self._enqueue(
                plain,
                dataset_id=dataset_id,
                parent_id=parent,
                base_settings=settings,
                max_operators=None,
                limit=remaining,
            )
            enqueued += added
            remaining -= added
        if blends and remaining > 0:
            enqueued += self._enqueue(
                blends,
                dataset_id=dataset_id,
                parent_id=parent,
                base_settings=settings,
                max_operators=COMBO_MAX_OPERATORS,
                limit=remaining,
            )
        self.store.kv_set(f"rescued:{parent}", {"enqueued": enqueued, "round": self._rescue_rounds(row) + 1})
        return enqueued

    def _rescue_candidates(
        self, row: Mapping[str, Any], repairs: Sequence[Mapping[str, Any]]
    ) -> tuple[list[Candidate], list[Candidate]]:
        _sign, sharpe, _fitness = effective(row)
        stage = max(3, int(row.get("stage") or 1))
        priority = URGENT + sharpe
        meta = {"rescue_of": int(row["id"]), "rescue_round": self._rescue_rounds(row) + 1}
        fields = tuple(str(item) for item in (row.get("fields") or []) if isinstance(item, str) and item)
        plain: list[Candidate] = []
        blends: list[Candidate] = []
        seen: set[str] = set()
        for item in repairs:
            expr = _text(item.get("expr"))
            if not expr or expr in seen or len(expr) > 2000:
                continue
            if "OPERATOR" in expr or "DATA_FIELD" in expr:
                continue
            seen.add(expr)
            candidate = Candidate(
                expr=expr,
                stage=stage,
                origin="llm_rescue",
                family="llm_rescue",
                priority=priority,
                fields=fields,
                settings_overrides=_sanitize_settings(item.get("settings")),
                meta=dict(meta),
            )
            if _is_blend(expr):
                blends.append(candidate)
            else:
                plain.append(candidate)
        return plain, blends

    def _rescue_payload(self, row: Mapping[str, Any]) -> dict[str, Any]:
        sign, sharpe, fitness = effective(row)
        expr = _text(row.get("expr"))
        try:
            signed = negate(expr) if sign < 0 and expr else expr
        except Exception as exc:
            _swallow(exc)
            signed = expr
        failing = _failing_checks(row.get("checks")) + _failing_checks(row.get("submit_checks"))
        names = {str(check.get("name") or "") for check in failing}
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        peers = _self_corr_peers(meta)
        target: float | None = None
        goals: list[str] = []
        if "SELF_CORRELATION" in names:
            limit = next(
                (_as_float(check.get("limit")) for check in failing if check.get("name") == "SELF_CORRELATION"),
                None,
            )
            self_goal, target = _self_corr_goal(peers, sharpe, limit if limit is not None else 0.7)
            goals.append(self_goal)
        if "PROD_CORRELATION" in names:
            goals.append(
                "PROD_CORRELATION failed: propose decorrelating transformations or blends with orthogonal "
                "signals from the leaderboard."
            )
        goal = " ".join(goals) or "Repair the failing IS checks while keeping the economic idea and low turnover."
        yearly = meta.get("yearly") if isinstance(meta.get("yearly"), (dict, list)) else None
        if yearly is not None and len(json.dumps(yearly, default=str)) > 1500:
            yearly = _clip(json.dumps(yearly, default=str), 1500)
        children: list[dict[str, Any]] = []
        parent_id = row.get("id")
        if parent_id is not None:
            for child in self.store.children_of(int(parent_id))[:12]:
                _csign, child_sharpe, child_fitness = effective(child)
                children.append(
                    {
                        "id": child.get("id"),
                        "expr": _clip(child.get("expr"), 300),
                        "status": child.get("status"),
                        "sharpe": child_sharpe,
                        "fitness": child_fitness,
                        "fail_names": child.get("fail_names"),
                        "is_pass": bool(child.get("is_pass")),
                        "submittable": bool(child.get("submittable")),
                        "prod_corr": child.get("prod_corr"),
                        "self_corr": child.get("self_corr"),
                    }
                )
        return {
            "expr": signed,
            "settings": row.get("settings") or {},
            "stats": {
                "sharpe": sharpe,
                "fitness": fitness,
                "turnover": row.get("turnover"),
                "returns": _signed(sign, row.get("returns")),
                "drawdown": row.get("drawdown"),
                "margin": row.get("margin"),
                "sub_sharpe": row.get("sub_sharpe"),
                "two_year_sharpe": row.get("two_year_sharpe"),
            },
            "failing_checks": failing[:20],
            "self_corr": row.get("self_corr"),
            "self_corr_peers": peers,
            "target_sharpe": target,
            "prod_corr": row.get("prod_corr"),
            "children": children,
            "yearly": yearly,
            "leaderboard": self.leaderboard(8),
            "memo": _clip(self.memo_text(), 1500),
            "goal": goal,
        }

    def _rescue_rounds(self, row: Mapping[str, Any]) -> int:
        meta = row.get("meta")
        if not isinstance(meta, dict):
            return 0
        raw = meta.get("rescue_round")
        if isinstance(raw, bool):
            raw = None
        number = _as_int(raw)
        if number is not None and number >= 0:
            return number
        if meta.get("rescue_of"):
            return 1
        return 0

    def _update_memo(self) -> str:
        text = self._chat(_messages("MEMO", _MEMO_TASK, self._memo_payload()), _MEMO_SCHEMA, effort=MEMO_EFFORT)
        body = _memo_body(text)
        _atomic_write(self.memo_path, body)
        return body

    def _memo_payload(self) -> dict[str, Any]:
        rows = self.store.query(
            "SELECT origin, family, dataset_id, expr, sharpe, fitness, turnover, is_pass, fail_names, "
            "prod_corr, self_corr, region FROM experiments WHERE status = 'done' ORDER BY id DESC LIMIT 500"
        )
        origins: dict[str, dict[str, int]] = {}
        families: dict[str, dict[str, int]] = {}
        datasets: dict[str, dict[str, Any]] = {}
        notable: list[dict[str, Any]] = []
        thresholds = self.pipeline.config.thresholds
        for row in rows:
            _sign, sharpe, fitness = effective(row)
            passed = bool(row.get("is_pass"))
            near = sharpe >= thresholds.near_pass_sharpe and fitness >= thresholds.near_pass_fitness
            _bump(origins, str(row.get("origin") or "-"), passed, near)
            _bump(families, str(row.get("family") or "-"), passed, near)
            dataset_id = str(row.get("dataset_id") or "-")
            slot = datasets.setdefault(dataset_id, {"n": 0, "best_sharpe": None})
            slot["n"] = int(slot["n"]) + 1
            best = slot.get("best_sharpe")
            if best is None or sharpe > float(best):
                slot["best_sharpe"] = round(sharpe, 4)
            notable.append(
                {
                    "expr": _clip(row.get("expr"), 180),
                    "dataset_id": row.get("dataset_id"),
                    "sharpe": round(sharpe, 4),
                    "fitness": round(fitness, 4),
                    "turnover": row.get("turnover"),
                    "is_pass": passed,
                    "fail_names": row.get("fail_names"),
                    "prod_corr": row.get("prod_corr"),
                    "self_corr": row.get("self_corr"),
                }
            )
        notable.sort(key=lambda item: (-float(item["sharpe"]), str(item["expr"])))
        top_datasets = [
            {"dataset_id": key, "n": value["n"], "best_sharpe": value["best_sharpe"]}
            for key, value in datasets.items()
        ]
        top_datasets.sort(key=lambda item: (-int(item["n"]), str(item["dataset_id"])))
        return {
            "by_origin": _rates(origins),
            "by_family": _rates(families),
            "top_datasets": top_datasets[:8],
            "crowded": self.crowded_summary(),
            "notable": notable[:12],
            "previous_memo": _clip(self.memo_text(), 2000),
        }


def _bump(bucket: dict[str, dict[str, int]], key: str, passed: bool, near: bool) -> None:
    rec = bucket.setdefault(key, {"n": 0, "is_pass": 0, "near_pass": 0})
    rec["n"] += 1
    rec["is_pass"] += int(passed)
    rec["near_pass"] += int(near)


def _rates(bucket: Mapping[str, Mapping[str, int]], limit: int = 15) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, rec in bucket.items():
        count = int(rec.get("n") or 0)
        passes = int(rec.get("is_pass") or 0)
        near = int(rec.get("near_pass") or 0)
        rows.append(
            {
                "name": name,
                "n": count,
                "is_pass": passes,
                "is_pass_rate": round(passes / count, 3) if count else 0,
                "near_pass": near,
                "near_pass_rate": round(near / count, 3) if count else 0,
            }
        )
    rows.sort(key=lambda item: (-int(item["n"]), str(item["name"])))
    return rows[:limit]


def _match_expr(expr: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not expr:
        return None
    exact = [row for row in rows if row.get("expr") == expr]
    if exact:
        return dict(exact[-1])
    best: Mapping[str, Any] | None = None
    best_len = 0
    for row in rows:
        source = row.get("expr") or ""
        if isinstance(source, str) and len(source) >= 12 and source in expr and len(source) > best_len:
            best = row
            best_len = len(source)
    return dict(best) if best is not None else None


def _on_near_miss(exprs: Sequence[str], near_exprs: set[str]) -> bool:
    for expr in exprs:
        if not expr:
            continue
        if expr in near_exprs:
            return True
        for near in near_exprs:
            if len(near) >= 12 and near in expr:
                return True
    return False


__all__ = ["PLATFORM_RULES", "AgentTeam"]
