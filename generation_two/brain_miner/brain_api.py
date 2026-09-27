"""HTTP client for the WorldQuant BRAIN REST API."""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import requests

API_ROOT = "https://api.worldquantbrain.com"
FAILED_STATUSES = frozenset({"ERROR", "FAIL", "FAILED", "CANCELLED", "UNKNOWN"})
_DAILY_LIMIT_RE = re.compile(r"(\d[\d,]*)\s+simulations?\s+away\s+from\s+breaching\s+the\s+daily\s+simulation\s+limit", re.I)


def daily_limit_remaining(message: str | None) -> int | None:
    """Parse BRAIN's 'You are N simulations away from breaching the daily simulation limit' warning."""
    match = _DAILY_LIMIT_RE.search(message or "")
    return int(match.group(1).replace(",", "")) if match else None

logger = logging.getLogger(__name__)


class BrainError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


class BrainAuthError(BrainError):
    pass


class ConcurrencyLimitError(BrainError):
    pass


@dataclass
class SimulationOutcome:
    status: str
    alpha_id: str | None = None
    message: str | None = None
    expr: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        # Near the daily limit BRAIN finishes the simulation but reports a WARNING status with the alpha id.
        return bool(self.alpha_id) and self.status not in FAILED_STATUSES


def _body_text(resp: requests.Response, limit: int = 500) -> str:
    try:
        return resp.text[:limit]
    except Exception:
        return ""


def _retry_after(resp: requests.Response) -> float:
    raw = resp.headers.get("Retry-After")
    if raw is None:
        return 0.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.0


class BrainClient:
    """Thread-safe BRAIN client with re-authentication, retries and Retry-After polling."""

    def __init__(
        self,
        email: str,
        password: str,
        *,
        session: requests.Session | None = None,
        api_root: str = API_ROOT,
        timeout: float = 60.0,
        max_retries: int = 8,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        reauth_margin: float = 900.0,
    ):
        self._email = email
        self._password = password
        self.session = session or requests.Session()
        self.api_root = api_root.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._reauth_margin = reauth_margin
        self._auth_lock = threading.RLock()
        self._auth_expiry = 0.0
        self.user_id: str | None = None
        self.permissions: list[str] = []

    def __repr__(self) -> str:
        return f"BrainClient(user_id={self.user_id!r})"

    def url(self, path: str) -> str:
        if path.startswith("http://") or path.startswith("https://"):
            return path
        return f"{self.api_root}/{path.lstrip('/')}"

    def authenticate(self) -> dict[str, Any]:
        with self._auth_lock:
            resp = self.session.post(
                self.url("/authentication"), auth=(self._email, self._password), timeout=self.timeout
            )
            if resp.status_code == 401 and "persona" in (resp.headers.get("WWW-Authenticate") or "").lower():
                raise BrainAuthError(
                    "BRAIN requires biometric (Persona) verification for this login; complete it in the web app and retry",
                    resp.status_code,
                )
            if resp.status_code not in (200, 201):
                raise BrainAuthError(f"authentication failed with HTTP {resp.status_code}", resp.status_code, _body_text(resp))
            data = resp.json() if resp.content else {}
            expiry = float(((data.get("token") or {}).get("expiry")) or 14400.0)
            self._auth_expiry = self._clock() + expiry
            self.user_id = (data.get("user") or {}).get("id")
            self.permissions = list(data.get("permissions") or [])
            logger.info("authenticated to BRAIN (token valid %.0f s)", expiry)
            return {"user_id": self.user_id, "permissions": self.permissions, "expiry": expiry}

    def ensure_auth(self) -> None:
        if self._clock() >= self._auth_expiry - self._reauth_margin:
            with self._auth_lock:
                if self._clock() >= self._auth_expiry - self._reauth_margin:
                    self.authenticate()

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        retry_429: bool = True,
    ) -> requests.Response:
        url = self.url(path)
        delay = 2.0
        reauthed = False
        last_error: str = ""
        for attempt in range(self.max_retries):
            self.ensure_auth()
            try:
                resp = self.session.request(method, url, params=params, json=json_body, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("BRAIN %s %s network error (%s); retry %d", method, path, type(exc).__name__, attempt + 1)
                self._sleep(delay)
                delay = min(delay * 2, 120.0)
                continue
            if resp.status_code == 401 and not reauthed:
                reauthed = True
                with self._auth_lock:
                    self._auth_expiry = 0.0
                continue
            if resp.status_code == 429:
                body = _body_text(resp)
                if not retry_429:
                    raise ConcurrencyLimitError("BRAIN rate/concurrency limit", 429, body)
                wait = _retry_after(resp) or delay
                logger.info("BRAIN 429 on %s; waiting %.1fs", path, wait)
                self._sleep(wait)
                delay = min(delay * 2, 120.0)
                continue
            if resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}"
                logger.warning("BRAIN %s %s -> %d; retry %d", method, path, resp.status_code, attempt + 1)
                self._sleep(delay)
                delay = min(delay * 2, 120.0)
                continue
            return resp
        raise BrainError(f"BRAIN {method} {path} failed after {self.max_retries} attempts ({last_error})")

    def get_json(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        resp = self.request("GET", path, params=params)
        if resp.status_code != 200:
            raise BrainError(f"GET {path} -> HTTP {resp.status_code}", resp.status_code, _body_text(resp))
        return resp.json()

    def poll(self, path: str, *, timeout: float = 3600.0, min_interval: float = 1.0) -> dict[str, Any]:
        """GET a progress-style resource until BRAIN stops sending Retry-After."""
        deadline = self._clock() + timeout
        while True:
            resp = self.request("GET", path)
            wait = _retry_after(resp)
            if wait > 0 and resp.status_code in (200, 201, 202):
                if self._clock() + wait > deadline:
                    raise BrainError(f"polling {path} timed out after {timeout:.0f}s", resp.status_code)
                self._sleep(max(wait, min_interval))
                continue
            if resp.status_code not in (200, 201):
                raise BrainError(f"poll {path} -> HTTP {resp.status_code}", resp.status_code, _body_text(resp))
            return resp.json() if resp.content else {}

    def start_simulations(self, payloads: Sequence[Mapping[str, Any]]) -> str:
        if not payloads:
            raise ValueError("no simulation payloads")
        if len(payloads) > 10:
            raise ValueError("BRAIN multi-simulation accepts at most 10 alphas")
        body: Any = dict(payloads[0]) if len(payloads) == 1 else [dict(p) for p in payloads]
        resp = self.request("POST", "/simulations", json_body=body, retry_429=False)
        if resp.status_code != 201 or not resp.headers.get("Location"):
            raise BrainError(f"simulation POST -> HTTP {resp.status_code}", resp.status_code, _body_text(resp))
        return resp.headers["Location"]

    def wait_simulation(self, progress_url: str, *, timeout: float = 3600.0) -> list[SimulationOutcome]:
        data = self.poll(progress_url, timeout=timeout)
        children = data.get("children")
        if not children:
            return [self._outcome(data)]
        outcomes = []
        for child_id in children:
            try:
                child = self.poll(f"/simulations/{child_id}", timeout=max(60.0, timeout / 4))
            except BrainError as exc:
                outcomes.append(SimulationOutcome(status="ERROR", message=str(exc)))
                continue
            outcomes.append(self._outcome(child))
        return outcomes

    @staticmethod
    def _outcome(data: Mapping[str, Any]) -> SimulationOutcome:
        regular = data.get("regular")
        expr = regular if isinstance(regular, str) else (regular or {}).get("code") if isinstance(regular, dict) else None
        status = str(data.get("status") or "UNKNOWN").upper()
        message = data.get("message")
        if status not in FAILED_STATUSES and not data.get("alpha"):
            status = "ERROR"
            message = message or "simulation completed without an alpha id"
        return SimulationOutcome(status=status, alpha_id=data.get("alpha"), message=message, expr=expr, raw=dict(data))

    def get_alpha(self, alpha_id: str) -> dict[str, Any]:
        return self.get_json(f"/alphas/{alpha_id}")

    def check_alpha(
        self, alpha_id: str, *, timeout: float = 900.0, pending_retries: int = 12, pending_wait: float = 15.0
    ) -> list[dict[str, Any]]:
        """Submission check; correlation checks can come back PENDING without Retry-After, so re-poll."""
        checks: list[dict[str, Any]] = []
        for attempt in range(pending_retries + 1):
            data = self.poll(f"/alphas/{alpha_id}/check", timeout=timeout)
            checks = list(((data.get("is") or {}).get("checks")) or [])
            pending = any(
                c.get("name") in ("SELF_CORRELATION", "PROD_CORRELATION") and c.get("result") == "PENDING" for c in checks
            )
            if not pending or attempt == pending_retries:
                return checks
            self._sleep(pending_wait)
        return checks

    def yearly_stats(self, alpha_id: str, *, timeout: float = 300.0) -> list[dict[str, Any]]:
        data = self.poll(f"/alphas/{alpha_id}/recordsets/yearly-stats", timeout=timeout)
        names = [p.get("name") for p in ((data.get("schema") or {}).get("properties") or [])]
        return [dict(zip(names, record)) for record in data.get("records") or []]

    def self_correlations(self, alpha_id: str, *, timeout: float = 300.0, limit: int = 5) -> list[dict[str, Any]]:
        data = self.poll(f"/alphas/{alpha_id}/correlations/self", timeout=timeout)
        names = [p.get("name") for p in ((data.get("schema") or {}).get("properties") or [])]
        rows = [dict(zip(names, record)) for record in data.get("records") or []]
        rows.sort(key=lambda r: -(r.get("correlation") or 0.0))
        return rows[:limit]

    def set_alpha_properties(
        self, alpha_id: str, *, name: str | None = None, tags: Iterable[str] | None = None, description: str | None = None
    ) -> None:
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if tags is not None:
            body["tags"] = list(tags)
        if description is not None:
            body["regular"] = {"description": description}
        if not body:
            return
        resp = self.request("PATCH", f"/alphas/{alpha_id}", json_body=body)
        if resp.status_code not in (200, 204):
            raise BrainError(f"PATCH alpha {alpha_id} -> HTTP {resp.status_code}", resp.status_code, _body_text(resp))

    def submit_alpha(self, alpha_id: str, *, timeout: float = 900.0) -> dict[str, Any]:
        resp = self.request("POST", f"/alphas/{alpha_id}/submit")
        if resp.status_code not in (200, 201, 202):
            raise BrainError(f"submit {alpha_id} -> HTTP {resp.status_code}", resp.status_code, _body_text(resp))
        if _retry_after(resp) > 0:
            return self.poll(f"/alphas/{alpha_id}/submit", timeout=timeout)
        return resp.json() if resp.content else {}

    def list_alphas(self, params: Mapping[str, Any]) -> dict[str, Any]:
        return self.get_json("/users/self/alphas", params=params)

    def operators(self) -> list[dict[str, Any]]:
        data = self.get_json("/operators")
        return list(data if isinstance(data, list) else data.get("results") or [])

    def simulation_options(self) -> dict[str, Any]:
        resp = self.request("OPTIONS", "/simulations")
        if resp.status_code != 200:
            raise BrainError(f"OPTIONS /simulations -> HTTP {resp.status_code}", resp.status_code)
        return resp.json()

    def _paginate(self, path: str, params: Mapping[str, Any], page_size: int = 50) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = self.get_json(path, params={**params, "limit": page_size, "offset": offset})
            batch = page.get("results") or []
            results.extend(batch)
            count = int(page.get("count") or 0)
            offset += len(batch)
            if not batch or offset >= count:
                return results

    def datasets(
        self, region: str, delay: int, universe: str, *, category: str | None = None, instrument_type: str = "EQUITY"
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"instrumentType": instrument_type, "region": region, "delay": delay, "universe": universe}
        if category:
            params["category"] = category
        return self._paginate("/data-sets", params)

    def data_fields(
        self,
        region: str,
        delay: int,
        universe: str,
        *,
        dataset_id: str | None = None,
        search: str | None = None,
        instrument_type: str = "EQUITY",
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"instrumentType": instrument_type, "region": region, "delay": delay, "universe": universe}
        if dataset_id:
            params["dataset.id"] = dataset_id
        if search:
            params["search"] = search
        return self._paginate("/data-fields", params)
