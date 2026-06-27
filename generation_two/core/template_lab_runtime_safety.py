"""P11 runtime safety lock for Template Lab sidecar workflows.

This module is pure/local. It reads a sidecar JSON config and never calls
WorldQuant, reads credentials, submits simulations, polls simulations, calls
Submit Alpha, or writes databases.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNTIME_MODE_PATH = ROOT / "generation_two" / "config" / "template_lab_runtime_mode.json"
SCHEMA_VERSION = "p11_v1"
ALLOWED_MODES = {"development_no_simulation", "dry_run_only", "live_simulation_unlocked"}
LIVE_UNLOCK_ENV = "WQ_ALLOW_LIVE_SIMULATION"
LIVE_UNLOCK_VALUE = "YES_I_UNDERSTAND"
BLOCKED_MESSAGE = "Blocked by P11 runtime safety lock. Current mode: {mode}."

DEFAULT_RUNTIME_MODE: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "mode": "development_no_simulation",
    "allow_worldquant_api": False,
    "allow_simulation_submit": False,
    "allow_simulation_poll": False,
    "allow_submit_alpha": False,
    "requires_explicit_live_unlock": True,
    "notes": "Default mode blocks real simulation while system is under construction.",
}


class RuntimeSafetyError(RuntimeError):
    """Raised before any live Template Lab simulation/API action can start."""


def load_runtime_mode(path: str | Path = DEFAULT_RUNTIME_MODE_PATH) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        payload: dict[str, Any] = {}
    else:
        try:
            value = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            value = {}
        payload = dict(value) if isinstance(value, Mapping) else {}
    config = dict(DEFAULT_RUNTIME_MODE)
    config.update({str(key): value for key, value in payload.items()})
    if config.get("mode") not in ALLOWED_MODES:
        config["mode"] = DEFAULT_RUNTIME_MODE["mode"]
    for key in ("allow_worldquant_api", "allow_simulation_submit", "allow_simulation_poll", "allow_submit_alpha", "requires_explicit_live_unlock"):
        config[key] = bool(config.get(key))
    return config


def is_live_simulation_allowed(
    *,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE_PATH,
    allow_live_simulation: bool = False,
    environ: Mapping[str, str] | None = None,
) -> bool:
    status = build_safety_status(
        runtime_mode_path=runtime_mode_path,
        allow_live_simulation=allow_live_simulation,
        environ=environ,
    )
    return bool(status["live_simulation_allowed"])


def assert_submit_allowed(
    *,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE_PATH,
    allow_live_simulation: bool = False,
    environ: Mapping[str, str] | None = None,
) -> None:
    status = build_safety_status(
        runtime_mode_path=runtime_mode_path,
        allow_live_simulation=allow_live_simulation,
        environ=environ,
    )
    if not status["submit_allowed"]:
        raise RuntimeSafetyError(_blocked_message(status, "submit"))


def assert_poll_allowed(
    *,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE_PATH,
    allow_live_simulation: bool = False,
    environ: Mapping[str, str] | None = None,
) -> None:
    status = build_safety_status(
        runtime_mode_path=runtime_mode_path,
        allow_live_simulation=allow_live_simulation,
        environ=environ,
    )
    if not status["poll_allowed"]:
        raise RuntimeSafetyError(_blocked_message(status, "poll"))


def assert_worldquant_api_allowed(
    *,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE_PATH,
    allow_live_simulation: bool = False,
    environ: Mapping[str, str] | None = None,
) -> None:
    status = build_safety_status(
        runtime_mode_path=runtime_mode_path,
        allow_live_simulation=allow_live_simulation,
        environ=environ,
    )
    if not status["worldquant_api_allowed"]:
        raise RuntimeSafetyError(_blocked_message(status, "worldquant_api"))


def assert_submit_alpha_allowed(
    *,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE_PATH,
    allow_live_simulation: bool = False,
    environ: Mapping[str, str] | None = None,
) -> None:
    status = build_safety_status(
        runtime_mode_path=runtime_mode_path,
        allow_live_simulation=allow_live_simulation,
        environ=environ,
    )
    if not status["submit_alpha_allowed"]:
        raise RuntimeSafetyError(_blocked_message(status, "submit_alpha"))


def build_safety_status(
    *,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE_PATH,
    allow_live_simulation: bool = False,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    config = load_runtime_mode(runtime_mode_path)
    env = os.environ if environ is None else environ
    env_unlock_present = str(env.get(LIVE_UNLOCK_ENV, "")).strip() == LIVE_UNLOCK_VALUE
    cli_unlock_present = bool(allow_live_simulation)
    live_unlock_satisfied = bool(cli_unlock_present and env_unlock_present)
    mode = str(config.get("mode") or DEFAULT_RUNTIME_MODE["mode"])
    live_mode = mode == "live_simulation_unlocked"
    requires_unlock = bool(config.get("requires_explicit_live_unlock", True))
    live_simulation_allowed = bool(live_mode and (not requires_unlock or live_unlock_satisfied))
    submit_allowed = bool(live_simulation_allowed and config.get("allow_simulation_submit"))
    poll_allowed = bool(live_simulation_allowed and config.get("allow_simulation_poll"))
    worldquant_api_allowed = bool(live_simulation_allowed and config.get("allow_worldquant_api"))
    submit_alpha_allowed = bool(live_simulation_allowed and config.get("allow_submit_alpha"))
    return {
        "schema_version": SCHEMA_VERSION,
        "runtime_mode_path": str(Path(runtime_mode_path)),
        "mode": mode,
        "submit_allowed": submit_allowed,
        "poll_allowed": poll_allowed,
        "worldquant_api_allowed": worldquant_api_allowed,
        "submit_alpha_allowed": submit_alpha_allowed,
        "live_simulation_allowed": live_simulation_allowed,
        "requires_explicit_live_unlock": requires_unlock,
        "allow_live_simulation_flag_present": cli_unlock_present,
        "live_unlock_env_var": LIVE_UNLOCK_ENV,
        "live_unlock_env_value_required": LIVE_UNLOCK_VALUE,
        "live_unlock_env_present": env_unlock_present,
        "live_unlock_satisfied": live_unlock_satisfied,
        "config": config,
        "blocked_message": BLOCKED_MESSAGE.format(mode=mode),
        "recommended_next_safe_command": "python generation_two\\tools\\run_template_lab_full_system_dry_run.py --verbose",
    }


def _blocked_message(status: Mapping[str, Any], action: str) -> str:
    mode = str(status.get("mode") or DEFAULT_RUNTIME_MODE["mode"])
    return (
        BLOCKED_MESSAGE.format(mode=mode)
        + f" Action blocked: {action}. "
        + f"Unlock requires --allow-live-simulation and {LIVE_UNLOCK_ENV}={LIVE_UNLOCK_VALUE} with mode live_simulation_unlocked."
    )
