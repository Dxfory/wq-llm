"""One-command mining service: environment checks, supervised multi-lane mining and the LLM agent team."""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .brain_api import BrainClient, BrainError
from .catalog import Catalog
from .config import DEFAULT_DATA_DIR, PACKAGE_DIR, MinerConfig, load_brain_login
from .pipeline import Pipeline
from .runner import MiningRunner
from .store import ExperimentStore

logger = logging.getLogger(__name__)

LOCAL_CONFIG = PACKAGE_DIR / "miner.local.json"
ACCOUNT_CONCURRENCY_LIMIT = 8
ACCOUNT_DAILY_LIMIT = 5000


@dataclass
class LaneSpec:
    region: str = "USA"
    universe: str = "TOP3000"
    delay: int = 1
    daily_budget: int = 2400
    concurrency: int = 5
    categories: list[str] | None = None
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.region}_{self.delay}_{self.universe}"


def default_lanes() -> list[LaneSpec]:
    return [LaneSpec(), LaneSpec(universe="TOP1000", daily_budget=600, concurrency=3)]


@dataclass
class ServiceConfig:
    lanes: list[LaneSpec] = field(default_factory=default_lanes)
    data_dir: Path = DEFAULT_DATA_DIR
    llm_enabled: bool = True
    llm_backend: str = "auto"
    evolve_every: int = 150
    memo_every: int = 300
    submitted_refresh_hours: float = 6.0
    restart_delay: float = 60.0

    @classmethod
    def load(cls, path: Path | None = None) -> "ServiceConfig":
        path = path or (Path(os.environ["WQ_MINER_CONFIG"]) if os.getenv("WQ_MINER_CONFIG") else None)
        if path is None and LOCAL_CONFIG.exists():
            path = LOCAL_CONFIG
        config = cls()
        if os.getenv("WQ_MINER_DATA_DIR"):
            config.data_dir = Path(os.environ["WQ_MINER_DATA_DIR"])
        if path is None:
            return config
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("data_dir"):
            config.data_dir = Path(raw["data_dir"]).expanduser()
        if raw.get("lanes"):
            config.lanes = [LaneSpec(**{k: v for k, v in lane.items() if k in LaneSpec.__dataclass_fields__}) for lane in raw["lanes"]]
        llm = raw.get("llm") or {}
        config.llm_enabled = bool(llm.get("enabled", config.llm_enabled))
        config.llm_backend = str(llm.get("backend", config.llm_backend))
        agents = raw.get("agents") or {}
        config.evolve_every = int(agents.get("evolve_every", config.evolve_every))
        config.memo_every = int(agents.get("memo_every", config.memo_every))
        for key in ("submitted_refresh_hours", "restart_delay"):
            if key in raw:
                setattr(config, key, float(raw[key]))
        return config


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""
    critical: bool = True


def make_llm_backend(kind: str = "auto") -> Any | None:
    if kind == "none":
        return None
    try:
        from .llm_backends import make_backend
    except ImportError:
        from .llm import LLMClient, LLMConfig

        client = LLMClient(LLMConfig.from_env())
        return client if client.is_configured() else None
    return make_backend(kind)


def describe(backend: Any | None) -> str:
    if backend is None:
        return "disabled"
    try:
        from .llm_backends import describe_backend

        return describe_backend(backend)
    except ImportError:
        return type(backend).__name__


def run_doctor(config: ServiceConfig, *, backend: Any | None = None, check_llm: bool = True) -> list[Check]:
    checks: list[Check] = []
    checks.append(
        Check("python", sys.version_info >= (3, 10), sys.version.split()[0], "install Python 3.10 or newer")
    )
    try:
        import requests  # noqa: F401

        checks.append(Check("requests", True, "installed"))
    except ImportError:
        checks.append(Check("requests", False, "missing", "pip install -r generation_two/brain_miner/requirements.txt"))
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo("America/New_York")
        checks.append(Check("timezone data", True, "America/New_York available"))
    except Exception as exc:
        checks.append(Check("timezone data", False, str(exc), "pip install tzdata"))
    try:
        config.data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=config.data_dir, delete=True):
            pass
        checks.append(Check("data dir", True, str(config.data_dir)))
    except OSError as exc:
        checks.append(Check("data dir", False, str(exc), "set WQ_MINER_DATA_DIR to a writable folder"))
    try:
        email, password = load_brain_login()
        checks.append(Check("BRAIN credentials", True, "found (env or secret file)"))
        client = BrainClient(email, password)
        info = client.authenticate()
        perms = set(info.get("permissions") or [])
        checks.append(Check("BRAIN login", True, f"user {info.get('user_id')}"))
        checks.append(
            Check(
                "BRAIN multi-simulation",
                "MULTI_SIMULATION" in perms,
                "enabled" if "MULTI_SIMULATION" in perms else "not available: batches fall back to single simulations",
                critical=False,
            )
        )
    except FileNotFoundError as exc:
        checks.append(Check("BRAIN credentials", False, str(exc), "export WQ_BRAIN_EMAIL and WQ_BRAIN_PASSWORD"))
    except BrainError as exc:
        checks.append(Check("BRAIN login", False, str(exc), "check the credentials; complete biometric verification in the web app if asked"))
    total_concurrency = sum(l.concurrency for l in config.lanes)
    total_budget = sum(l.daily_budget for l in config.lanes)
    checks.append(
        Check(
            "lane limits",
            total_concurrency <= ACCOUNT_CONCURRENCY_LIMIT and total_budget <= ACCOUNT_DAILY_LIMIT - 500,
            f"{len(config.lanes)} lanes, concurrency {total_concurrency}/{ACCOUNT_CONCURRENCY_LIMIT}, daily budget {total_budget}/{ACCOUNT_DAILY_LIMIT}",
            "lower lane concurrency/daily_budget in the config",
            critical=False,
        )
    )
    try:
        from .hypothesis_library import library_path

        for region in sorted({l.region for l in config.lanes}):
            path = library_path(region, 1, "TOP3000")
            checks.append(Check(f"hypothesis library {region}", path.exists(), str(path.name), "optional: LLM agents build it over time", critical=False))
    except ImportError:
        pass
    if check_llm and config.llm_enabled:
        backend = backend if backend is not None else make_llm_backend(config.llm_backend)
        if backend is None:
            checks.append(
                Check("LLM backend", False, "none found", "install grok CLI and run `grok login --device-auth` (or set WQ_LLM_* for an API)", critical=False)
            )
        else:
            detail = describe(backend)
            health = getattr(backend, "health_check", None)
            if callable(health):
                ok, message = health()
                checks.append(Check("LLM backend", ok, f"{detail}: {message}", "run `grok login --device-auth`" if not ok else "", critical=False))
            else:
                checks.append(Check("LLM backend", backend.is_configured(), detail, critical=False))
    return checks


def render_checks(checks: Iterable[Check]) -> str:
    lines = []
    for c in checks:
        mark = "OK  " if c.ok else ("FAIL" if c.critical else "WARN")
        lines.append(f"[{mark}] {c.name}: {c.detail}" + (f"\n        -> {c.fix}" if not c.ok and c.fix else ""))
    return "\n".join(lines)


class MiningService:
    def __init__(
        self,
        config: ServiceConfig,
        client: BrainClient,
        backend: Any | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        runner_factory: Callable[..., MiningRunner] = MiningRunner,
    ):
        self.config = config
        self.client = client
        self.backend = backend
        self.sleep = sleep
        self.runner_factory = runner_factory
        self.stop_event = threading.Event()
        self.runners: dict[str, MiningRunner] = {}
        self.stores: dict[str, ExperimentStore] = {}
        self._threads: list[threading.Thread] = []

    def lane_config(self, spec: LaneSpec) -> MinerConfig:
        cfg = MinerConfig.from_env(data_dir=Path(self.config.data_dir) / spec.name)
        cfg.max_concurrent = max(1, int(spec.concurrency))
        cfg.daily_sim_budget = int(spec.daily_budget)
        if "MULTI_SIMULATION" not in set(self.client.permissions or ["MULTI_SIMULATION"]):
            cfg.batch_size = 1
        cfg.base_settings = cfg.base_settings.with_overrides(
            region=spec.region, universe=spec.universe, delay=spec.delay, **dict(spec.settings)
        )
        return cfg

    def build_runner(self, spec: LaneSpec) -> MiningRunner:
        cfg = self.lane_config(spec)
        store = self.stores.get(spec.name) or ExperimentStore(cfg.db_path)
        self.stores[spec.name] = store
        catalog = Catalog(self.client, Path(self.config.data_dir) / "catalog", spec.region, spec.delay, spec.universe)
        pipeline = Pipeline(store, cfg, catalog=catalog)
        researcher = team = None
        llm_workers = 1
        if self.backend is not None:
            from .llm_research import LLMResearcher

            llm_root = Path(self.config.data_dir) / "llm"
            researcher = LLMResearcher(self.backend, store, pipeline, catalog, cache_dir=llm_root / spec.region)
            try:
                from .agent_team import AgentTeam

                team = AgentTeam(self.backend, store, pipeline, catalog, researcher, memo_path=llm_root / f"memo_{spec.name}.md")
            except ImportError:
                team = None
            llm_workers = int(getattr(getattr(self.backend, "config", None), "max_parallel", 2) or 2)
        return self.runner_factory(
            self.client,
            store,
            pipeline,
            cfg,
            researcher=researcher,
            team=team,
            name=spec.name,
            llm_workers=llm_workers,
            evolve_every=self.config.evolve_every,
            memo_every=self.config.memo_every,
        )

    def refresh_submitted(self) -> int:
        try:
            data = self.client.list_alphas({"limit": 100, "offset": 0, "status": "ACTIVE"})
        except BrainError as exc:
            logger.warning("could not list submitted alphas: %s", exc)
            return 0
        codes = [
            a["regular"]["code"] for a in data.get("results") or [] if isinstance(a.get("regular"), dict) and a["regular"].get("code")
        ]
        for store in self.stores.values():
            store.kv_set("submitted_alphas", codes)
        return len(codes)

    def _run_lane(self, spec: LaneSpec) -> None:
        while not self.stop_event.is_set():
            runner = self.build_runner(spec)
            self.runners[spec.name] = runner
            try:
                runner.run(auto_seed=True, seed_categories=spec.categories, idle_exit=False)
            except Exception:
                logger.exception("[%s] lane crashed; restarting in %.0fs", spec.name, self.config.restart_delay)
            finally:
                runner.shutdown(wait=False)
            if not self.stop_event.is_set():
                self.stop_event.wait(self.config.restart_delay)

    def start(self) -> None:
        for spec in self.config.lanes:
            thread = threading.Thread(target=self._run_lane, args=(spec,), name=spec.name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self.stop_event.set()
        for runner in list(self.runners.values()):
            runner.stop()

    def wait(self, timeout: float | None = None) -> None:
        deadline = None if timeout is None else time.time() + timeout
        for thread in self._threads:
            remaining = None if deadline is None else max(0.0, deadline - time.time())
            thread.join(remaining)

    def run_forever(self, poll_seconds: float = 5.0) -> None:
        self.start()
        last_refresh = 0.0
        while not self.stop_event.is_set():
            ready = len(self.stores) == len(self.config.lanes)
            if ready and time.time() - last_refresh >= self.config.submitted_refresh_hours * 3600.0:
                count = self.refresh_submitted()
                last_refresh = time.time()
                logger.info("refreshed %d submitted alphas for agent context", count)
            self.stop_event.wait(poll_seconds)
