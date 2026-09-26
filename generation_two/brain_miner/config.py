"""Configuration for the BRAIN mining engine."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PACKAGE_DIR / "data"
DEFAULT_SECRET_FILE = Path.home() / ".config" / "wq_brain" / "credential.json"

# Regions whose simulated PnL includes trading costs, so -x is not the mirror of x.
COST_ASYMMETRIC_REGIONS = frozenset({"CHN"})


@dataclass(frozen=True)
class SimSettings:
    region: str = "USA"
    universe: str = "TOP3000"
    delay: int = 1
    decay: int = 6
    neutralization: str = "SUBINDUSTRY"
    truncation: float = 0.08
    pasteurization: str = "ON"
    nanHandling: str = "ON"
    unitHandling: str = "VERIFY"
    maxTrade: str = "OFF"
    language: str = "FASTEXPR"
    visualization: bool = False
    testPeriod: str = "P5Y0M0D"

    def as_dict(self) -> dict[str, Any]:
        return {"instrumentType": "EQUITY", **asdict(self)}

    def with_overrides(self, **overrides: Any) -> "SimSettings":
        known = {k: v for k, v in overrides.items() if k in self.__dataclass_fields__}
        return replace(self, **known)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SimSettings":
        return cls().with_overrides(**dict(data))


def simulation_payload(expr: str, settings: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(settings)
    body.setdefault("instrumentType", "EQUITY")
    return {"type": "REGULAR", "settings": body, "regular": expr}


@dataclass
class Thresholds:
    probe_expand_sharpe: float = 0.7
    group_stage_sharpe: float = 0.8
    group_stage_fitness: float = 0.3
    refine_stage_sharpe: float = 1.25
    combo_min_sharpe: float = 1.0
    near_pass_sharpe: float = 1.2
    near_pass_fitness: float = 0.8
    max_turnover: float = 0.7


@dataclass
class MinerConfig:
    data_dir: Path = DEFAULT_DATA_DIR
    secret_file: Path = DEFAULT_SECRET_FILE
    max_concurrent: int = 6
    batch_size: int = 10
    sim_timeout: float = 3600.0
    check_timeout: float = 900.0
    max_lookback: int = 512
    max_operators: int = 12
    max_children_per_parent: int = 24
    max_expansions_per_field: int = 40
    max_followups_per_field: int = 60
    auto_seed_min_pending: int = 60
    min_active_datasets: int = 3
    # BRAIN enforces a daily simulation limit per account (US Eastern day); leave headroom for manual work.
    daily_sim_budget: int = 3000
    daily_limit_reserve: int = 500
    auto_seed_fields_per_dataset: int = 60
    report_every_seconds: float = 600.0
    thresholds: Thresholds = field(default_factory=Thresholds)
    base_settings: SimSettings = field(default_factory=SimSettings)

    @property
    def db_path(self) -> Path:
        return Path(self.data_dir) / "miner.db"

    @property
    def catalog_dir(self) -> Path:
        return Path(self.data_dir) / "catalog"

    @property
    def log_dir(self) -> Path:
        return Path(self.data_dir) / "logs"

    @classmethod
    def from_env(cls, **overrides: Any) -> "MinerConfig":
        config = cls()
        env_map = {
            "WQ_MINER_DATA_DIR": ("data_dir", Path),
            "WQ_BRAIN_SECRET_FILE": ("secret_file", Path),
            "WQ_MINER_MAX_CONCURRENT": ("max_concurrent", int),
            "WQ_MINER_BATCH_SIZE": ("batch_size", int),
        }
        for env_key, (attr, cast) in env_map.items():
            raw = os.getenv(env_key)
            if raw:
                setattr(config, attr, cast(raw))
        for key, value in overrides.items():
            if value is not None and hasattr(config, key):
                setattr(config, key, value)
        config.batch_size = max(1, min(10, int(config.batch_size)))
        config.max_concurrent = max(1, int(config.max_concurrent))
        return config


def load_brain_login(secret_file: Path | None = None) -> tuple[str, str]:
    email = os.getenv("WQ_BRAIN_EMAIL")
    password = os.getenv("WQ_BRAIN_PASSWORD")
    if email and password:
        return email, password
    path = Path(os.getenv("WQ_BRAIN_SECRET_FILE") or secret_file or DEFAULT_SECRET_FILE).expanduser()
    if not path.exists():
        raise FileNotFoundError(
            f"BRAIN login not found: set WQ_BRAIN_EMAIL/WQ_BRAIN_PASSWORD or create {path}"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        email, password = data.get("email"), data.get("password")
    else:
        email, password = data[0], data[1]
    if not email or not password:
        raise ValueError(f"BRAIN login file {path} is missing email or password")
    return str(email), str(password)
