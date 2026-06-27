"""Run a controlled simulation queue through the safe simulator core.

This sidecar reads a controlled simulation queue and policy, then either
plans rows in dry-run mode or executes simulations through SimulatorTester.
It never submits alphas, writes databases, calls GUI/Step wrappers, or changes
runtime generation behavior.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import types
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "queue": ROOT / "generation_two" / "memory" / "controlled_simulation_queue.jsonl",
    "policy": ROOT / "generation_two" / "memory" / "controlled_simulation_policy.json",
    "out": ROOT / "generation_two" / "memory" / "controlled_simulation_results.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "controlled_simulation_run_summary.md",
}

DEFAULT_QUEUE_SETTINGS = {
    "language": "Fast Expression",
    "instrument_type": "Equity",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "neutralization": "SECTOR",
    "decay": 0,
    "pasteurization": "On",
    "truncation": 0.08,
}

AUTH_URL = "https://api.worldquantbrain.com/authentication"
DEFAULT_HTTP_TIMEOUT_SECONDS = 60
AUTH_HTTP_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class ControlledSimulationSettings:
    """Simulation settings payload matching SimulatorTester's dataclass shape."""

    region: str = "USA"
    universe: str = "TOP3000"
    instrumentType: str = "EQUITY"
    delay: int = 1
    decay: int = 0
    neutralization: str = "INDUSTRY"
    truncation: float = 0.08
    pasteurization: str = "ON"
    unitHandling: str = "VERIFY"
    nanHandling: str = "OFF"
    maxTrade: str = "OFF"
    language: str = "FASTEXPR"
    visualization: bool = False
    testPeriod: str = "P5Y0M0D"


@dataclass(frozen=True)
class ControlledRegionConfig:
    """Minimal region config shape required by SimulatorTester.submit_simulation."""

    region: str
    universe: str
    delay: int = 1
    neutralization: str = "INDUSTRY"

TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
PLACEHOLDER_RE = re.compile(r"(<\s*field\s*>|\{\s*field\s*\}|\b(?:OPERATOR|DATA_FIELD)[A-Za-z0-9_]*\b)")

FORBIDDEN_TERMS = {
    "bucket",
    "fnd44_cashflow_accruals",
    "power",
    "quantile",
    "self_corr",
    "signed_power",
    "trade_when",
    "ts_backfill",
}
FORBIDDEN_PREFIXES = ("group_", "vec_", "reduce_")
UNARY_OPERATORS = {"abs", "log", "rank", "sqrt", "zscore"}
BINARY_OPERATORS = {"add", "and", "divide", "greater", "less", "multiply", "or", "subtract"}
WINDOW_OPERATORS = {
    "ts_arg_max",
    "ts_arg_min",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
}
RATE_LIMIT_MARKERS = (
    "429",
    "rate limit",
    "too many requests",
    "concurrent_simulation_limit_exceeded",
)
INVALID_FIELD_MARKERS = (
    "unknown variable",
    "attempted to use unknown variable",
    "attempted to use inaccessible",
    "invalid field",
    "inaccessible field",
)


def safe_read_json(path: str | Path) -> Tuple[Optional[Any], Dict[str, Any]]:
    path = Path(path)
    status = _base_status(path)
    if not path.exists():
        status["status"] = "missing"
        return None, status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return None, status
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        status["status"] = "malformed"
        status["error"] = str(exc)
        return None, status
    status["status"] = "ok"
    status["record_count"] = 1
    return payload, status


def safe_read_jsonl(path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = Path(path)
    status = _base_status(path)
    if not path.exists():
        status["status"] = "missing"
        return [], status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status
    records: List[Dict[str, Any]] = []
    malformed = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(item, dict):
            malformed += 1
            continue
        item.setdefault("_source_line_number", line_number)
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return records, status


def run_controlled_simulation_queue(
    *,
    queue_path: str | Path,
    policy_path: str | Path,
    max_items: Optional[int] = None,
    execute: bool = False,
    seed: Optional[int] = None,
    simulator_factory: Optional[Callable[[], Any]] = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    policy_payload, policy_status = safe_read_json(policy_path)
    queue_records, queue_status = safe_read_jsonl(queue_path)
    policy = policy_payload if isinstance(policy_payload, dict) else {}
    mode = "execute" if execute else "dry_run"
    generated = generated_at(seed)

    safety_refusals = validate_policy(policy, policy_status)
    results: List[Dict[str, Any]] = []
    counters: Counter[str] = Counter()
    blocked_reasons: Counter[str] = Counter()
    stop_reason = ""

    if execute and safety_refusals:
        for reason in safety_refusals:
            blocked_reasons[reason] += 1
        summary = _summary(
            mode=mode,
            generated_at_value=generated,
            total_read=len(queue_records),
            counters=counters,
            blocked_reasons=blocked_reasons,
            safety_refusals=safety_refusals,
            input_status={"queue": queue_status, "policy": policy_status},
            stop_reason="execution_refused_by_policy",
        )
        return results, summary

    max_batch_size = _positive_int(policy.get("max_batch_size"), 10)
    hard_limit = min(max_batch_size, 10)
    if max_items is not None:
        hard_limit = min(hard_limit, max(0, int(max_items)))

    planned_rows: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    accepted_count = 0
    for row_index, row in enumerate(queue_records, start=1):
        base = _base_result(row)
        reasons = validate_queue_row(row)
        if reasons:
            for reason in reasons:
                blocked_reasons[reason] += 1
            counters["skipped"] += 1
            results.append(
                {
                    **base,
                    "simulation_status": "skipped_safety_block",
                    "error_message": "; ".join(reasons),
                    "raw_result_summary": {"blocked_reasons": reasons, "source_line_number": row.get("_source_line_number", row_index)},
                }
            )
            continue
        if accepted_count >= hard_limit:
            blocked_reasons["not_selected_due_to_max_batch_size"] += 1
            counters["skipped"] += 1
            results.append(
                {
                    **base,
                    "simulation_status": "skipped_max_batch_size",
                    "error_message": "not_selected_due_to_max_batch_size",
                    "raw_result_summary": {"max_batch_size": hard_limit},
                }
            )
            continue
        accepted_count += 1
        if not execute:
            counters["planned"] += 1
            results.append(
                {
                    **base,
                    "simulation_status": "dry_run_planned",
                    "error_message": "",
                    "raw_result_summary": {
                        "mode": "dry_run",
                        "settings": _settings_payload(row.get("settings")),
                        "warning": "dry-run only; no WorldQuant call and no Submit Alpha action",
                    },
                }
            )
            continue
        planned_rows.append((row, base))

    if not execute:
        summary = _summary(
            mode=mode,
            generated_at_value=generated,
            total_read=len(queue_records),
            counters=counters,
            blocked_reasons=blocked_reasons,
            safety_refusals=safety_refusals,
            input_status={"queue": queue_status, "policy": policy_status},
            stop_reason=stop_reason,
        )
        return results, summary

    try:
        if execute:
            _console("Initializing lightweight headless Brain simulator client...")
        simulator = (simulator_factory or _default_simulator_factory)()
    except Exception as exc:
        for _, base in planned_rows:
            counters["failed"] += 1
            results.append(
                {
                    **base,
                    "simulation_status": "simulation_failed",
                    "error_message": f"simulator_initialization_failed: {exc}",
                    "raw_result_summary": {"exception_type": type(exc).__name__},
                }
            )
        summary = _summary(
            mode=mode,
            generated_at_value=generated,
            total_read=len(queue_records),
            counters=counters,
            blocked_reasons=blocked_reasons,
            safety_refusals=safety_refusals,
            input_status={"queue": queue_status, "policy": policy_status},
            stop_reason="simulator_initialization_failed",
        )
        return results, summary

    error_count = 0
    stop_on_errors = _positive_int(policy.get("stop_on_error_count"), 3)
    cooldown = max(0, _positive_int(policy.get("cooldown_seconds_between_runs"), 0))
    for index, (row, base) in enumerate(planned_rows):
        if stop_reason:
            counters["skipped"] += 1
            results.append(
                {
                    **base,
                    "simulation_status": "skipped_after_stop",
                    "error_message": stop_reason,
                    "raw_result_summary": {"stop_reason": stop_reason},
                }
            )
            continue
        if index > 0 and cooldown:
            sleeper(cooldown)
        counters["executed"] += 1
        result_record = _execute_one(simulator, row, base)
        results.append(result_record)
        if result_record["simulation_status"] == "simulation_succeeded":
            counters["succeeded"] += 1
            continue

        counters["failed"] += 1
        error_count += 1
        error_message = str(result_record.get("error_message") or "")
        if _is_rate_limit(error_message) and policy.get("stop_on_rate_limit", True) is not False:
            stop_reason = "stopped_on_rate_limit"
        elif _is_invalid_field(error_message) and policy.get("stop_on_invalid_field", True) is not False:
            stop_reason = "stopped_on_invalid_field"
        elif error_count >= stop_on_errors:
            stop_reason = "stopped_on_error_count"

    summary = _summary(
        mode=mode,
        generated_at_value=generated,
        total_read=len(queue_records),
        counters=counters,
        blocked_reasons=blocked_reasons,
        safety_refusals=safety_refusals,
        input_status={"queue": queue_status, "policy": policy_status},
        stop_reason=stop_reason,
    )
    return results, summary


def validate_policy(policy: Dict[str, Any], policy_status: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    if policy_status.get("status") != "ok":
        reasons.append(f"policy_file_{policy_status.get('status', 'unknown')}")
    if policy.get("auto_submit_allowed") is True:
        reasons.append("policy_auto_submit_allowed_true")
    if policy.get("policy_status") != "controlled_simulation":
        reasons.append("policy_status_not_controlled_simulation")
    if _numeric_gt(policy.get("max_concurrent_simulations"), 2):
        reasons.append("max_concurrent_simulations_above_2")
    if _numeric_gt(policy.get("max_batch_size"), 10):
        reasons.append("max_batch_size_above_10")
    return _dedupe_ordered(reasons)


def validate_queue_row(row: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    expression = str(row.get("expression") or row.get("proposed_variant_expression") or "").strip()
    if row.get("auto_submit_allowed") is True:
        reasons.append("queue_auto_submit_allowed_true")
    if not expression:
        reasons.append("missing_expression")
    if expression:
        reasons.extend(validate_expression(expression))
    return _dedupe_ordered(reasons)


def validate_expression(expression: str) -> List[str]:
    reasons: List[str] = []
    normalized = str(expression).lower()
    tokens = {token.lower() for token in TOKEN_RE.findall(str(expression))}
    if PLACEHOLDER_RE.search(str(expression)):
        reasons.append("unreplaced_placeholder")
    if not _balanced_parentheses(str(expression)):
        reasons.append("malformed_parentheses")
    for term in FORBIDDEN_TERMS:
        if term in tokens or re.search(rf"\b{re.escape(term)}\s*\(", normalized):
            reasons.append(f"hard_block:{term}")
    for token in tokens:
        for prefix in FORBIDDEN_PREFIXES:
            if token.startswith(prefix):
                reasons.append(f"hard_block:{prefix}*")
    reasons.extend(_malformed_call_reasons(str(expression)))
    return _dedupe_ordered(reasons)


def map_simulation_settings(settings_payload: Optional[Dict[str, Any]] = None) -> Any:
    settings = _settings_payload(settings_payload)
    return ControlledSimulationSettings(
        region=str(settings["region"]).upper(),
        universe=str(settings["universe"]).upper(),
        instrumentType=_map_choice(settings["instrument_type"], {"Equity": "EQUITY"}, "EQUITY"),
        delay=int(settings["delay"]),
        decay=int(settings["decay"]),
        neutralization=str(settings["neutralization"]).upper(),
        truncation=float(settings["truncation"]),
        pasteurization=_map_choice(settings["pasteurization"], {"On": "ON", "Off": "OFF"}, "ON"),
        language=_map_choice(settings["language"], {"Fast Expression": "FASTEXPR"}, "FASTEXPR"),
    )


def map_region_config(settings: Any) -> ControlledRegionConfig:
    return ControlledRegionConfig(
        region=str(getattr(settings, "region", "USA") or "USA").upper(),
        universe=str(getattr(settings, "universe", "TOP3000") or "TOP3000").upper(),
        delay=int(getattr(settings, "delay", 1) or 1),
        neutralization=str(getattr(settings, "neutralization", "INDUSTRY") or "INDUSTRY").upper(),
    )


def map_region_configs_for_simulator(
    settings_payloads: Iterable[Optional[Dict[str, Any]]],
) -> Dict[str, ControlledRegionConfig]:
    configs: Dict[str, ControlledRegionConfig] = {}
    for payload in settings_payloads:
        settings = map_simulation_settings(payload)
        configs[settings.region] = map_region_config(settings)
    if "USA" not in configs:
        default_settings = map_simulation_settings(DEFAULT_QUEUE_SETTINGS)
        configs["USA"] = map_region_config(default_settings)
    return configs


def render_markdown_summary(summary: Dict[str, Any]) -> str:
    lines = [
        "# Controlled Simulation Run Summary",
        "",
        "## Mode",
        "",
        f"- mode: {summary.get('mode')}",
        "- Submit Alpha: disabled",
        "- Warning: no Submit Alpha endpoint is called by this runner.",
        "",
        "## Counts",
        "",
        f"- total read: {summary.get('total_read', 0)}",
        f"- planned: {summary.get('planned', 0)}",
        f"- executed: {summary.get('executed', 0)}",
        f"- succeeded: {summary.get('succeeded', 0)}",
        f"- failed: {summary.get('failed', 0)}",
        f"- skipped: {summary.get('skipped', 0)}",
        "",
        "## Safety Refusals",
        "",
    ]
    lines.extend(_markdown_counter(summary.get("safety_refusals")))
    lines.extend(["", "## Blocked Or Skipped Reasons", ""])
    lines.extend(_markdown_counter(summary.get("blocked_reasons")))
    lines.extend(["", "## Stop Reason", ""])
    lines.append(f"- {summary.get('stop_reason') or 'None.'}")
    lines.append("")
    return "\n".join(lines)


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(
        "".join(json.dumps(_json_safe(record), sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run controlled simulation queue sidecar.")
    parser.add_argument("--queue", default=str(DEFAULTS["queue"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--execute", action="store_true", help="Explicitly allow real WorldQuant simulation calls.")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    results, summary = run_controlled_simulation_queue(
        queue_path=args.queue,
        policy_path=args.policy,
        max_items=args.max_items,
        execute=bool(args.execute),
        seed=args.seed,
    )
    write_jsonl(args.out, results)
    write_text(args.summary_out, render_markdown_summary(summary))
    print(f"Controlled simulation results written: {args.out}")
    print(f"Controlled simulation summary written: {args.summary_out}")
    print(f"Mode: {summary['mode']}")
    print(f"Total read: {summary['total_read']}")
    print(f"Planned: {summary['planned']}")
    print(f"Executed: {summary['executed']}")
    print(f"Succeeded: {summary['succeeded']}")
    print(f"Failed: {summary['failed']}")
    print(f"Skipped: {summary['skipped']}")
    print("Submit Alpha: disabled")
    return 0 if not summary.get("safety_refusals") or not args.execute else 2


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _execute_one(simulator: Any, row: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    expression = str(row.get("expression") or row.get("proposed_variant_expression") or "").strip()
    settings = map_simulation_settings(row.get("settings"))
    region = getattr(settings, "region", "USA")
    _apply_queue_region_config(simulator, settings)
    try:
        queue_id = str(base.get("queue_id") or row.get("queue_id") or "")
        _console(f"Submitting queue_id={queue_id} region={region} expression={expression[:160]}")
        progress_url = simulator.submit_simulation(expression, region, settings)
        _console(f"submit_simulation returned progress_url={progress_url or '<none>'} queue_id={queue_id}")
        if not progress_url:
            return {
                **base,
                "simulation_status": "simulation_failed",
                "error_message": "failed_to_submit_simulation",
                "raw_result_summary": {"submit_simulation_returned": None},
            }
        progress_callback = _make_console_progress_callback(queue_id)
        result = simulator.monitor_simulation(
            progress_url,
            expression,
            region,
            settings,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        return {
            **base,
            "simulation_status": "simulation_failed",
            "error_message": str(exc),
            "raw_result_summary": {"exception_type": type(exc).__name__},
        }

    return _result_from_simulation(base, result)


def _apply_queue_region_config(simulator: Any, settings: Any) -> None:
    region_configs = getattr(simulator, "region_configs", None)
    if not isinstance(region_configs, dict):
        return
    region_configs[str(getattr(settings, "region", "USA") or "USA").upper()] = map_region_config(settings)


def _result_from_simulation(base: Dict[str, Any], result: Any) -> Dict[str, Any]:
    success = bool(getattr(result, "success", False))
    error_message = str(getattr(result, "error_message", "") or "")
    raw_summary = _simulation_raw_summary(result, success)
    return {
        **base,
        "simulation_status": "simulation_succeeded" if success else "simulation_failed",
        "alpha_id": str(getattr(result, "alpha_id", "") or ""),
        "simulation_url": str(getattr(result, "simulation_url", "") or ""),
        "sharpe": _metric(result, "sharpe"),
        "fitness": _metric(result, "fitness"),
        "returns": _metric(result, "returns"),
        "turnover": _metric(result, "turnover"),
        "drawdown": _metric(result, "drawdown"),
        "margin": _metric(result, "margin"),
        "long_count": _metric(result, "longCount"),
        "short_count": _metric(result, "shortCount"),
        "error_message": error_message,
        "raw_result_summary": raw_summary,
    }


def _default_simulator_factory() -> Any:
    brain_client = HeadlessBrainClient()
    brain_client.setup_auth()
    SimulatorTester = _load_core_module("simulator_tester").SimulatorTester
    region_configs = map_region_configs_for_simulator([DEFAULT_QUEUE_SETTINGS])
    return SimulatorTester(
        session=brain_client.sess,
        region_configs=region_configs,
        template_generator=brain_client,
    )


class HeadlessBrainClient:
    """Minimal authenticated WorldQuant Brain client for simulate-only runners."""

    def __init__(self, credentials_path: str | Path | None = None, http_timeout: int | None = None):
        import requests

        self.credentials_path = Path(credentials_path) if credentials_path else _resolve_credentials_path()
        self.http_timeout = http_timeout or _get_http_timeout_seconds()
        self.sess = requests.Session()
        self.template_validator = None
        self._credentials: Optional[List[str]] = None

    def setup_auth(self) -> None:
        from requests.auth import HTTPBasicAuth

        credentials = self._credentials or _load_worldquant_credentials(self.credentials_path)
        self._credentials = list(credentials)
        username = str(credentials[0])
        password = str(credentials[1])
        _console("Authenticating lightweight headless Brain client...")
        response = self.sess.post(
            AUTH_URL,
            auth=HTTPBasicAuth(username, password),
            timeout=AUTH_HTTP_TIMEOUT_SECONDS,
        )
        if response.status_code != 201:
            raise RuntimeError(f"execute mode authentication failed: HTTP {response.status_code}")
        self.sess.headers.update({"Content-Type": "application/json", "Accept": "application/json"})
        session_token = response.headers.get("X-WQB-Session-Token")
        if session_token:
            self.sess.headers.update({"X-WQB-Session-Token": session_token})
        _console("Lightweight headless Brain authentication succeeded.")

    def make_api_request(self, method: str, url: str, max_retries: int = 2, **kwargs: Any) -> Any:
        kwargs.setdefault("timeout", self.http_timeout)
        last_response = None
        for attempt in range(max(1, int(max_retries))):
            response = self.sess.request(method.upper(), url, **kwargs)
            last_response = response
            if response.status_code != 401:
                return response
            if attempt < max(1, int(max_retries)) - 1:
                _console("Brain request returned 401; re-authenticating and retrying.")
                self.setup_auth()
        return last_response


def _load_worldquant_credentials(credentials_path: str | Path) -> List[str]:
    path = Path(credentials_path)
    if not path.exists() or not path.is_file():
        raise RuntimeError("execute mode could not load WQ credentials from WQ_CREDENTIALS_PATH")
    content = path.read_text(encoding="utf-8").strip()
    username = ""
    password = ""
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        lines = [line.strip() for line in content.splitlines()]
        if len(lines) >= 2:
            username, password = lines[0], lines[1]
    else:
        if isinstance(payload, list) and len(payload) >= 2:
            username, password = str(payload[0]), str(payload[1])
    if not username or not password:
        raise RuntimeError("execute mode could not load WQ credentials from WQ_CREDENTIALS_PATH")
    return [username, password]


def _resolve_credentials_path() -> Path:
    credentials_path = os.environ.get("WQ_CREDENTIALS_PATH")
    if credentials_path:
        return Path(credentials_path)
    default_path = ROOT / "generation_two" / "credential.txt"
    if default_path.exists():
        return default_path
    raise RuntimeError("execute mode requires WQ_CREDENTIALS_PATH or generation_two/credential.txt")


def _get_http_timeout_seconds(default: int = DEFAULT_HTTP_TIMEOUT_SECONDS) -> int:
    return _positive_int(os.environ.get("WQ_HTTP_TIMEOUT_SECONDS"), default)


def _load_core_module(module_name: str) -> Any:
    package_name = "_controlled_runner_core"
    core_dir = ROOT / "generation_two" / "core"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(core_dir)]  # type: ignore[attr-defined]
        sys.modules[package_name] = package
    full_name = f"{package_name}.{module_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, core_dir / f"{module_name}.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load core module: {module_name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def _base_result(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "queue_id": row.get("queue_id") or "",
        "expression": str(row.get("expression") or row.get("proposed_variant_expression") or "").strip(),
        "source_alpha_id": row.get("source_alpha_id") or "",
        "safe_queue_id": row.get("safe_queue_id") or "",
        "simulation_status": "",
        "alpha_id": "",
        "sharpe": None,
        "fitness": None,
        "returns": None,
        "turnover": None,
        "drawdown": None,
        "margin": None,
        "long_count": None,
        "short_count": None,
        "error_message": "",
        "raw_result_summary": {},
        "auto_submit_allowed": False,
        "submitted_alpha": False,
    }


def _settings_payload(settings_payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    payload = dict(DEFAULT_QUEUE_SETTINGS)
    if isinstance(settings_payload, dict):
        payload.update({key: value for key, value in settings_payload.items() if value not in (None, "")})
    return payload


def _summary(
    *,
    mode: str,
    generated_at_value: str,
    total_read: int,
    counters: Counter[str],
    blocked_reasons: Counter[str],
    safety_refusals: Sequence[str],
    input_status: Dict[str, Dict[str, Any]],
    stop_reason: str,
) -> Dict[str, Any]:
    safety_counter = Counter(safety_refusals)
    return {
        "generated_at": generated_at_value,
        "mode": mode,
        "total_read": total_read,
        "planned": counters.get("planned", 0),
        "executed": counters.get("executed", 0),
        "succeeded": counters.get("succeeded", 0),
        "failed": counters.get("failed", 0),
        "skipped": counters.get("skipped", 0),
        "blocked_reasons": dict(sorted(blocked_reasons.items())),
        "safety_refusals": dict(sorted(safety_counter.items())),
        "input_file_status": input_status,
        "stop_reason": stop_reason,
        "auto_submit_allowed": False,
        "submitted_alpha": False,
        "warning": "Submit Alpha remains disabled; this sidecar writes JSONL/Markdown only.",
    }


def _malformed_call_reasons(expression: str) -> List[str]:
    reasons: List[str] = []
    for operator, args_text in _function_calls(expression):
        op = operator.lower()
        args = _split_top_level_args(args_text)
        if op in UNARY_OPERATORS and len(args) != 1:
            reasons.append(f"malformed_call:{op}")
        if op in BINARY_OPERATORS and len(args) < 2:
            reasons.append(f"malformed_call:{op}")
        if op in WINDOW_OPERATORS and len(args) != 2:
            reasons.append(f"malformed_call:{op}")
    if list(OPERATOR_RE.finditer(expression)) and not _balanced_parentheses(expression):
        reasons.append("malformed_expression")
    return reasons


def _function_calls(expression: str) -> List[Tuple[str, str]]:
    calls: List[Tuple[str, str]] = []
    for match in OPERATOR_RE.finditer(expression):
        operator = match.group(1)
        open_index = expression.find("(", match.start())
        close_index = _matching_paren_index(expression, open_index)
        if close_index is not None:
            calls.append((operator, expression[open_index + 1 : close_index]))
    return calls


def _split_top_level_args(args_text: str) -> List[str]:
    args: List[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(args_text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            arg = args_text[start:index].strip()
            if arg:
                args.append(arg)
            start = index + 1
    tail = args_text[start:].strip()
    if tail:
        args.append(tail)
    return args


def _matching_paren_index(text: str, open_index: int) -> Optional[int]:
    if open_index < 0 or open_index >= len(text) or text[open_index] != "(":
        return None
    depth = 0
    for index in range(open_index, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _balanced_parentheses(expression: str) -> bool:
    depth = 0
    for char in expression:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _map_choice(value: Any, mapping: Dict[str, str], default: str) -> str:
    for source, target in mapping.items():
        if str(value).strip().lower() == source.lower():
            return target
    return default


def _metric(result: Any, name: str) -> Any:
    value = getattr(result, name, None)
    if value is None:
        return None
    return value


def _simulation_raw_summary(result: Any, success: bool) -> Dict[str, Any]:
    raw_data = str(getattr(result, "raw_data", "") or "")
    summary: Dict[str, Any] = {
        "success": success,
        "error_classification": str(getattr(result, "error_classification", "") or ""),
        "has_raw_data": bool(raw_data),
        "has_checks": bool(getattr(result, "checks", "") or ""),
    }
    if raw_data:
        try:
            decoded = json.loads(raw_data)
        except json.JSONDecodeError:
            decoded = {}
        if isinstance(decoded, dict):
            for key in ("last_http_status", "last_response_text", "progress_url", "stale_progress_warning"):
                if key in decoded:
                    summary[key] = decoded[key]
    return summary


def _is_rate_limit(error_message: str) -> bool:
    lower = error_message.lower()
    return any(marker in lower for marker in RATE_LIMIT_MARKERS)


def _is_invalid_field(error_message: str) -> bool:
    lower = error_message.lower()
    return any(marker in lower for marker in INVALID_FIELD_MARKERS)


def _numeric_gt(value: Any, limit: int) -> bool:
    try:
        return float(value) > limit
    except (TypeError, ValueError):
        return False


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else default
    except (TypeError, ValueError):
        return default


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _dedupe_ordered(values: Sequence[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _markdown_counter(counter: Any) -> List[str]:
    if not isinstance(counter, dict) or not counter:
        return ["- None."]
    return [f"- {key}: {counter[key]}" for key in sorted(counter)]


def _console(message: str) -> None:
    print(f"[controlled_runner] {message}", flush=True)


def _make_console_progress_callback(queue_id: str) -> Callable[[float, str, str], None]:
    warning_every = _positive_int(os.environ.get("WQ_SIM_PROGRESS_WARNING_EVERY"), 60)
    state = {"last_print": 0.0, "last_status": ""}

    def callback(progress_percent: float, message: str, api_status: str) -> None:
        now = time.time()
        status = str(api_status or "")
        should_print = (
            state["last_print"] == 0.0
            or now - float(state["last_print"]) >= warning_every
            or status != state["last_status"]
            or progress_percent >= 100.0
        )
        if not should_print:
            return
        state["last_print"] = now
        state["last_status"] = status
        _console(
            f"poll queue_id={queue_id} status={status or 'UNKNOWN'} "
            f"progress={progress_percent:.1f}% message={str(message)[:160]}"
        )

    return callback


if __name__ == "__main__":
    raise SystemExit(main())
