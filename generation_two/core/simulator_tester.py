"""
Simulator Tester Module
Handles simulation submission and monitoring
"""

import logging
import os
import requests
import re
import threading
import time
import json
from typing import Dict, Optional, List, Callable
from dataclasses import dataclass
from concurrent.futures import Future, ThreadPoolExecutor

from .runtime_generation_stats import get_runtime_generation_stats

logger = logging.getLogger(__name__)


SIMULATION_COMPILE_ERROR_PATTERNS = (
    "fastexpr",
    "compile",
    "compiler",
    "syntax",
    "unexpected character",
    "unknown variable",
    "attempted to use unknown variable",
    "unknown operator",
    "attempted to use inaccessible",
    "invalid number of inputs",
    "should be exactly",
    "should be at least",
    "does not support event inputs",
    "expects only event inputs",
    "required attribute",
)


def _get_positive_int_env(name: str, default: int) -> int:
    """Read a positive integer environment variable with a safe fallback."""
    try:
        value = int(os.environ.get(name, default))
        return value if value > 0 else default
    except (TypeError, ValueError):
        logger.warning(f"Invalid {name} value; using default {default}")
        return default


@dataclass
class SimulationSettings:
    """Configuration for simulation parameters

    All alphas are risk neutralized (neutralization is never "NONE")
    """
    region: str = "USA"
    universe: str = "TOP3000"
    instrumentType: str = "EQUITY"
    delay: int = 1
    decay: int = 0
    neutralization: str = "INDUSTRY"  # Always risk neutralized, never "NONE"
    truncation: float = 0.08
    pasteurization: str = "ON"
    unitHandling: str = "VERIFY"
    nanHandling: str = "OFF"
    maxTrade: str = "OFF"
    language: str = "FASTEXPR"
    visualization: bool = False
    testPeriod: str = "P5Y0M0D"


@dataclass
class SimulationResult:
    """Result from a simulation with comprehensive data"""
    template: str
    region: str
    settings: SimulationSettings
    # Core metrics
    sharpe: float = 0.0
    fitness: float = 0.0
    turnover: float = 0.0
    returns: float = 0.0
    drawdown: float = 0.0
    margin: float = 0.0
    longCount: int = 0
    shortCount: int = 0
    # Additional metrics (from API)
    pnl: float = 0.0  # PnL data
    volatility: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    avg_return: float = 0.0
    # Correlation data (stored as JSON string)
    correlations: str = ""  # JSON string of correlation data
    power_pool_corr: str = ""  # Power pool correlations
    prod_corr: str = ""  # Production correlations
    # Checks and validation
    checks: str = ""  # JSON string of checks
    # Status
    success: bool = False
    error_message: str = ""
    alpha_id: str = ""
    error_classification: str = ""
    timestamp: float = 0.0
    simulation_url: str = ""
    # Raw data for future analysis
    raw_data: str = ""  # JSON string of full API response


class SimulatorTester:
    """
    Handles simulation submission and monitoring

    Separated from template generation for modularity.
    """

    def __init__(self, session: requests.Session, region_configs: Dict, template_generator=None):
        """
        Initialize simulator tester

        Args:
            session: Authenticated requests session
            region_configs: Region configuration dictionary
            template_generator: Optional reference to template generator for re-authentication
        """
        self.sess = session
        self.region_configs = region_configs
        self.template_generator = template_generator  # For re-authentication if needed
        self.max_workers = _get_positive_int_env("WQ_SIM_MAX_WORKERS", 2)
        self.brain_max_concurrent = _get_positive_int_env(
            "WQ_BRAIN_MAX_CONCURRENT",
            min(2, self.max_workers)
        )
        self.poll_interval = _get_positive_int_env("WQ_SIM_POLL_INTERVAL", 5)
        self.sim_max_runtime_seconds = _get_positive_int_env("WQ_SIM_MAX_RUNTIME_SECONDS", 900)
        self.sim_stale_progress_seconds = _get_positive_int_env("WQ_SIM_STALE_PROGRESS_SECONDS", 1800)
        self.sim_progress_warning_every = _get_positive_int_env("WQ_SIM_PROGRESS_WARNING_EVERY", 60)
        self.http_timeout_seconds = _get_positive_int_env("WQ_HTTP_TIMEOUT_SECONDS", 60)
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self.brain_submission_semaphore = threading.BoundedSemaphore(self.brain_max_concurrent)
        self._brain_progress_urls = set()
        self._brain_progress_lock = threading.Lock()
        self.active_simulations = {}  # {alpha_id: Future}

    def _classify_simulation_failure(self, error_message: str, status_data: Optional[Dict] = None) -> str:
        """Classify Brain failures without treating lifecycle states as FASTEXPR errors."""
        message = str(error_message or "")
        lower = message.lower()

        if "stale" in lower and "progress" in lower:
            return "simulation_stale_timeout"
        if "timeout" in lower:
            return "simulation_runtime_timeout"
        if "alpha id" in lower or "alpha_id" in lower:
            return "simulation_missing_alpha_id"
        if any(pattern in lower for pattern in SIMULATION_COMPILE_ERROR_PATTERNS):
            return "simulation_compile_error"
        if status_data and isinstance(status_data, dict):
            status = str(status_data.get("status", "")).upper()
            if status in {"FAIL", "FAILED", "ERROR"} and any(
                pattern in lower for pattern in SIMULATION_COMPILE_ERROR_PATTERNS
            ):
                return "simulation_compile_error"
        if "failed to submit" in lower:
            return "simulation_submission_error"
        return "simulation_api_error"

    def _record_simulation_counter(self, name: str):
        try:
            get_runtime_generation_stats().increment(name)
        except Exception:
            logger.debug("Unable to record runtime stat %s", name, exc_info=True)

    def _maybe_learn_from_simulation_error(self, template: str, error_message: str, status_data: Optional[Dict] = None):
        """Send only real FASTEXPR/compiler failures into validator learning/refeed paths."""
        classification = self._classify_simulation_failure(error_message, status_data)
        if classification != "simulation_compile_error":
            if classification in {"simulation_runtime_timeout", "simulation_stale_timeout"}:
                self._record_simulation_counter("simulation_timeout_no_refeed")
            logger.debug(
                "Skipping validator refeed for simulation lifecycle issue: %s (%s)",
                classification,
                str(error_message)[:120],
            )
            return classification

        self._record_simulation_counter("simulation_compile_error_refeed")
        if self.template_generator and hasattr(self.template_generator, 'template_validator'):
            validator = self.template_generator.template_validator
            if validator:
                validator.learn_from_simulation_error(template, error_message)
        return classification

    def _extract_alpha_id_from_response(self, data: Dict) -> str:
        """Best-effort alpha id extraction from known response shapes only."""
        if not isinstance(data, dict):
            return ""

        for key in ("alpha", "alpha_id", "alphaId", "id"):
            raw = data.get(key)
            if isinstance(raw, dict):
                raw = raw.get("id") or raw.get("alpha") or raw.get("alpha_id")
            if isinstance(raw, (tuple, list)):
                raw = raw[0] if raw else ""
            if raw:
                return str(raw)
        return ""

    def _missing_alpha_result(
        self,
        template: str,
        region: str,
        settings: SimulationSettings,
        alpha_id: str = "",
        simulation_url: str = "",
        raw_data: str = "",
    ) -> SimulationResult:
        self._record_simulation_counter("simulation_missing_alpha_id")
        return SimulationResult(
            template=template,
            region=region,
            settings=settings,
            success=False,
            error_message="simulation_missing_alpha_id",
            error_classification="simulation_missing_alpha_id",
            alpha_id=alpha_id,
            timestamp=time.time(),
            simulation_url=simulation_url,
            raw_data=raw_data,
        )

    def _short_response_text(self, response) -> str:
        text = str(getattr(response, "text", "") or "")
        return text[:500]

    def _monitor_raw_summary(
        self,
        progress_url: str,
        last_http_status: Optional[int] = None,
        last_response_text: str = "",
        response_data: Optional[Dict] = None,
        stale_progress_warning: bool = False,
    ) -> str:
        payload = {
            "progress_url": progress_url,
            "last_http_status": last_http_status,
            "last_response_text": str(last_response_text or "")[:500],
            "stale_progress_warning": bool(stale_progress_warning),
        }
        if isinstance(response_data, dict):
            payload["response_status"] = response_data.get("status")
            payload["response_progress"] = response_data.get("progress")
            payload["response_message"] = response_data.get("message")
        return json.dumps(payload)

    def _error_with_http_context(self, message: str, last_http_status: Optional[int], last_response_text: str) -> str:
        parts = [str(message)]
        if last_http_status is not None:
            parts.append(f"last_http_status={last_http_status}")
        if last_response_text:
            parts.append(f"last_response={str(last_response_text)[:160]}")
        return "; ".join(parts)

    def _track_brain_submission(self, progress_url: str):
        """Track an acquired Brain slot until monitoring completes."""
        with self._brain_progress_lock:
            self._brain_progress_urls.add(progress_url)

    def _release_brain_submission(self, progress_url: str):
        """Release a Brain slot only for submissions acquired by this tester."""
        with self._brain_progress_lock:
            if progress_url not in self._brain_progress_urls:
                return
            self._brain_progress_urls.remove(progress_url)

        try:
            self.brain_submission_semaphore.release()
        except ValueError:
            logger.warning("Brain submission semaphore was already fully released")

    def _has_single_argument_call(self, expr: str, op_name: str) -> bool:
        """Roughly detect calls like add(x), subtract(x), multiply(x), divide(x)."""
        pattern = rf"\b{re.escape(op_name)}\s*\(([^()]*)\)"
        for match in re.finditer(pattern, expr, flags=re.IGNORECASE):
            inside = match.group(1).strip()
            if inside and "," not in inside:
                return True
        return False

    def _iter_call_arg_strings(self, expr: str, op_name: str):
        """Yield raw argument strings for calls like op_name(...), supporting nested parentheses."""
        pattern = r"\b" + re.escape(op_name) + r"\s*\("
        for match in re.finditer(pattern, expr, flags=re.IGNORECASE):
            start = match.end()
            depth = 1
            i = start

            while i < len(expr) and depth > 0:
                char = expr[i]
                if char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                i += 1

            if depth == 0:
                yield expr[start:i - 1]

    def _split_top_level_args(self, arg_string: str) -> list:
        """Split function arguments by top-level commas only."""
        args = []
        current = []
        depth = 0

        for char in arg_string:
            if char == "(":
                depth += 1
                current.append(char)
            elif char == ")":
                depth -= 1
                current.append(char)
            elif char == "," and depth == 0:
                arg = "".join(current).strip()
                if arg:
                    args.append(arg)
                current = []
            else:
                current.append(char)

        final_arg = "".join(current).strip()
        if final_arg:
            args.append(final_arg)

        return args

    def _iter_call_spans(self, expr: str, op_name: str):
        """Yield (start, end, raw_args) for calls like op_name(...), supporting nested parentheses."""
        pattern = r"\b" + re.escape(op_name) + r"\s*\("
        for match in re.finditer(pattern, expr, flags=re.IGNORECASE):
            start_args = match.end()
            depth = 1
            i = start_args

            while i < len(expr) and depth > 0:
                char = expr[i]
                if char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                i += 1

            if depth == 0:
                yield match.start(), i, expr[start_args:i - 1]

    def _repair_single_arg_binary_ops(self, expr: str) -> str:
        """Repair binary arithmetic operators accidentally generated with one argument.

        Examples:
            add(x)      -> add(x, 0)
            subtract(x) -> subtract(x, 0)
            multiply(x) -> multiply(x, 1)
            divide(x)   -> divide(x, 1)
        """
        if not expr:
            return expr

        neutral_args = {
            "add": "0",
            "subtract": "0",
            "multiply": "1",
            "divide": "1",
        }

        result = str(expr)
        changed_any = False

        # Multiple passes handle nested or repeated expressions safely.
        for _ in range(3):
            changed = False

            for op_name, neutral_arg in neutral_args.items():
                spans = list(self._iter_call_spans(result, op_name))

                for start, end, inside in reversed(spans):
                    args = self._split_top_level_args(inside)

                    if len(args) == 1:
                        repaired_call = f"{op_name}({args[0]}, {neutral_arg})"
                        result = result[:start] + repaired_call + result[end:]
                        changed = True
                        changed_any = True

            if not changed:
                break

        if changed_any:
            logger.info(
                f"Repaired single-argument binary operator(s): "
                f"{str(expr)[:120]} -> {result[:120]}"
            )

        return result

    def _get_db_path(self) -> str:
        """Best-effort database path lookup for learned event-input fields."""
        if self.template_generator is not None:
            if hasattr(self.template_generator, "db_path"):
                return self.template_generator.db_path
            validator = getattr(self.template_generator, "template_validator", None)
            if validator is not None and hasattr(validator, "db_path"):
                return validator.db_path
        return "generation_two_backtests.db"

    def _extract_candidate_field_ids(self, expr: str) -> set:
        """Extract likely field ids from a FASTEXPR expression."""
        if not expr:
            return set()

        tokens = re.findall(r"\b[a-z][a-z0-9_]{3,}\b", str(expr).lower())
        excluded = {
            "add", "subtract", "multiply", "divide", "power", "signed_power",
            "abs", "log", "sqrt", "inverse", "min", "max", "rank", "zscore",
            "winsorize", "scale", "sign", "reverse", "densify", "if_else",
            "and", "or", "not", "true", "false", "nan", "filter", "to_nan",
            "is_nan", "group_neutralize", "group_rank", "group_zscore",
            "group_mean", "group_backfill",
        }

        fields = set()
        for token in tokens:
            if token in excluded:
                continue
            if token.startswith("ts_") or token.startswith("vec_") or token.startswith("group_"):
                continue
            if "_" in token and len(token) >= 6:
                fields.add(token)
        return fields

    def _load_event_input_fields_from_db(self) -> set:
        """Load DB-marked event/vector fields for pre-submission rejection."""
        try:
            import sqlite3
            db_path = self._get_db_path()
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            tables = {
                row[0]
                for row in cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "field_types" not in tables:
                conn.close()
                return set()

            cols = [row[1] for row in cursor.execute("PRAGMA table_info(field_types)").fetchall()]
            field_col = "field_id" if "field_id" in cols else ("id" if "id" in cols else None)
            if not field_col:
                conn.close()
                return set()

            where_parts = []
            if "is_event_input" in cols:
                where_parts.append("COALESCE(is_event_input, 0) = 1")
            if "field_type" in cols:
                where_parts.append("LOWER(COALESCE(field_type, '')) IN ('event', 'events', 'vector', 'vectors', 'event_learned')")
            if "category" in cols:
                where_parts.append("LOWER(COALESCE(category, '')) LIKE '%event%'")
            if "field_data" in cols:
                where_parts.append("LOWER(COALESCE(field_data, '')) LIKE '%\"event%'")
                where_parts.append("LOWER(COALESCE(field_data, '')) LIKE '%\"vector%'")

            if not where_parts:
                conn.close()
                return set()

            sql = f"SELECT DISTINCT {field_col} FROM field_types WHERE " + " OR ".join(where_parts)
            fields = {
                str(row[0]).lower()
                for row in cursor.execute(sql).fetchall()
                if row and row[0]
            }

            conn.close()
            return fields

        except Exception as e:
            logger.debug(f"Could not load event-input field list from DB: {e}")
            return set()

    def _should_reject_before_simulation(self, expr: str, region: str = None, delay: int = None) -> tuple:
        """Hard pre-simulation validator.

        Reject expressions that are very likely to fail before spending a
        WorldQuant Brain simulation request.
        """
        if not expr or not str(expr).strip():
            return True, "empty expression"

        expr_str = str(expr)
        expr_lower = expr_str.lower()

        bad_keywords = [
            "DATA_FIELD",
            "OPERATOR",
            "daily_event",
            "event_",
            "announcement",
            "record_end_time",
            "record_start_time",
            "timestamp",
            "news31_amertimestamp",
            "news31_apactimestamp",
            "news_timestamp",
        ]

        for keyword in bad_keywords:
            if keyword.lower() in expr_lower:
                return True, f"blocked keyword before simulation: {keyword}"

        db_event_fields = self._load_event_input_fields_from_db()
        if db_event_fields:
            used_fields = self._extract_candidate_field_ids(expr_lower)
            event_hits = sorted(used_fields.intersection(db_event_fields))
            if event_hits:
                return True, f"blocked DB-marked event input field before simulation: {event_hits[:5]}"

        bad_operator_names = [
            "ts_subtract",
            "ts_log",
            "ts_sqrt",
            "ts_divide",
            "ts_multiply",
            "ts_add",
        ]

        for op_name in bad_operator_names:
            if re.search(r"\b" + re.escape(op_name) + r"\s*\(", expr_lower):
                return True, f"blocked unsupported operator before simulation: {op_name}"
        unary_ops = [
            "log",
            "sqrt",
            "abs",
            "reverse",
            "sign",
        ]

        for op_name in unary_ops:
            for inside in self._iter_call_arg_strings(expr_lower, op_name):
                args = self._split_top_level_args(inside)
                if len(args) > 1:
                    return True, f"{op_name} appears to have too many inputs"

        binary_like_ops = [
            "add",
            "subtract",
            "multiply",
            "divide",
            "min",
            "max",
            "power",
            "signed_power",
        ]

        for op_name in binary_like_ops:
            if self._has_single_argument_call(expr_lower, op_name):
                return True, f"{op_name} appears to have only one input"

        return False, ""

    def submit_simulation(
        self,
        template: str,
        region: str,
        settings: SimulationSettings
    ) -> Optional[str]:
        """
        Submit a template for simulation

        Args:
            template: Alpha expression
            region: Region code
            settings: Simulation settings

        Returns:
            Progress URL if successful, None otherwise
        """
        acquired_brain_slot = False
        try:
            from dataclasses import asdict

            region_config = self.region_configs.get(region)
            if not region_config:
                logger.error(f"Unknown region: {region}")
                return None

            # Verify session has cookies before making request (for debugging)
            if not self.sess.cookies:
                logger.warning("⚠️ Session has no cookies - authentication may have expired")
                # Try to re-authenticate if template_generator is available
                if self.template_generator:
                    logger.info("Attempting to re-authenticate...")
                    self.template_generator.setup_auth()

                # Repair common LLM-generated parameter-count mistakes before hard rejection.
            template = self._repair_single_arg_binary_ops(template)

            # Final hard guard: reject binary operators that still have one argument after repair.
            for _bad_binary_op in ["add", "subtract", "multiply", "divide"]:
                if self._has_single_argument_call(str(template).lower(), _bad_binary_op):
                    logger.warning(
                        f"Rejected after repair: {_bad_binary_op} still appears to have only one input | "
                        f"template={str(template)[:200]}"
                    )
                    return None

            should_reject, reject_reason = self._should_reject_before_simulation(
                template,
                region=region,
                delay=getattr(settings, "delay", None)
            )
            if should_reject:
                logger.warning(
                    f"Rejected before simulation: {reject_reason} | template={str(template)[:200]}"
                )
                return None

            # Prepare simulation data in the correct format
            # Update settings with region-specific values
            settings_dict = asdict(settings)
            settings_dict['region'] = region
            settings_dict['universe'] = region_config.universe
            settings_dict['instrumentType'] = settings.instrumentType

            # Ensure neutralization is always risk neutralized (never "NONE")
            # Use region-specific default if neutralization is NONE or empty
            if settings_dict.get('neutralization') == 'NONE' or not settings_dict.get('neutralization'):
                try:
                    from .region_config import get_default_neutralization
                    settings_dict['neutralization'] = get_default_neutralization(region)
                    logger.info(f"⚠️ Neutralization was NONE or empty, using default risk neutralization: {settings_dict['neutralization']}")
                except ImportError:
                    # Try to get from region_config if available
                    if hasattr(region_config, 'neutralization'):
                        settings_dict['neutralization'] = region_config.neutralization
                    else:
                        settings_dict['neutralization'] = 'INDUSTRY'  # Fallback
                    logger.warning(f"⚠️ Neutralization was NONE or empty, using fallback: {settings_dict['neutralization']}")

            # Final check: ensure neutralization is never "NONE"
            if settings_dict.get('neutralization') == 'NONE':
                settings_dict['neutralization'] = 'INDUSTRY'
                logger.warning(f"⚠️ Forced neutralization from NONE to INDUSTRY (all alphas must be risk neutralized)")

            simulation_data = {
                'type': 'REGULAR',
                'settings': settings_dict,
                'regular': template
            }

            self.brain_submission_semaphore.acquire()
            acquired_brain_slot = True

            # Use make_api_request if available, otherwise use session directly
            if self.template_generator and hasattr(self.template_generator, 'make_api_request'):
                response = self.template_generator.make_api_request(
                    'POST',
                    'https://api.worldquantbrain.com/simulations',
                    json=simulation_data
                )
            else:
                # Fallback to direct session usage (maintains backward compatibility)
                response = self.sess.post(
                    'https://api.worldquantbrain.com/simulations',
                    json=simulation_data,
                    timeout=self.http_timeout_seconds,
                )

            if response.status_code == 201:
                progress_url = response.headers.get('Location')
                if not progress_url:
                    logger.error("No Location header in response")
                    self.brain_submission_semaphore.release()
                    acquired_brain_slot = False
                    return None
                self._track_brain_submission(progress_url)
                acquired_brain_slot = False
                logger.info(f"Submitted simulation: {progress_url} for region {region}")
                return progress_url
            elif response.status_code == 401:
                logger.error(f"Authentication expired - session cookies may have been lost")
                if self.template_generator and hasattr(self.template_generator, "setup_auth"):
                    logger.info("Attempting to re-authenticate before retrying simulation submit...")
                    self.template_generator.setup_auth()
                    if hasattr(self.template_generator, 'make_api_request'):
                        response = self.template_generator.make_api_request(
                            'POST',
                            'https://api.worldquantbrain.com/simulations',
                            json=simulation_data
                        )
                    else:
                        response = self.sess.post(
                            'https://api.worldquantbrain.com/simulations',
                            json=simulation_data,
                            timeout=self.http_timeout_seconds,
                        )
                    if response.status_code == 201:
                        progress_url = response.headers.get('Location')
                        if progress_url:
                            self._track_brain_submission(progress_url)
                            acquired_brain_slot = False
                            logger.info(f"Submitted simulation after re-auth: {progress_url} for region {region}")
                            return progress_url
                logger.error(f"Response: {response.text}")
                self.brain_submission_semaphore.release()
                acquired_brain_slot = False
                return None
            else:
                logger.error(f"Failed to submit simulation: {response.status_code} - {response.text}")
                self.brain_submission_semaphore.release()
                acquired_brain_slot = False
                return None

        except Exception as e:
            if acquired_brain_slot:
                self.brain_submission_semaphore.release()
            logger.error(f"Error submitting simulation: {e}")
            return None

    def monitor_simulation(
        self,
        progress_url: str,
        template: str,
        region: str,
        settings: SimulationSettings,
        max_wait_time: Optional[int] = None,
        progress_callback: Optional[Callable[[float, str, str], None]] = None
    ) -> SimulationResult:
        """
        Monitor a simulation until completion

        Args:
            progress_url: Progress URL from submission
            template: Original template
            region: Region code
            settings: Simulation settings
            max_wait_time: Maximum wait time in seconds
            progress_callback: Optional callback(progress_percent, message, api_status) for progress updates

        Returns:
            SimulationResult
        """
        try:
            if max_wait_time is None:
                max_wait_time = self.sim_max_runtime_seconds
            start_time = time.time()
            alpha_id = ""
            last_status = ""
            last_progress_update = 0
            simulation_id = str(progress_url or "")
            first_seen_time = start_time
            last_progress_value = None
            last_progress_change_time = start_time
            last_progress_warning_time = 0
            stale_progress_warning = False
            last_http_status = None
            last_response_text = ""
            last_response_data = None
            poll_count = 0

            while time.time() - start_time < max_wait_time:
                poll_count += 1
                # Use make_api_request if available for better session persistence
                if self.template_generator and hasattr(self.template_generator, 'make_api_request'):
                    response = self.template_generator.make_api_request(
                        'GET',
                        progress_url
                    )
                else:
                    response = self.sess.get(progress_url, timeout=self.http_timeout_seconds)
                last_http_status = getattr(response, "status_code", None)
                last_response_text = self._short_response_text(response)

                if response.status_code == 401:
                    logger.warning("Session expired, need to re-authenticate")
                    # Try to re-authenticate if template_generator is available
                    if self.template_generator:
                        logger.info("Attempting to re-authenticate...")
                        self.template_generator.setup_auth()
                        # Retry the request
                        if hasattr(self.template_generator, 'make_api_request'):
                            response = self.template_generator.make_api_request(
                                'GET',
                                progress_url
                            )
                        else:
                            response = self.sess.get(progress_url, timeout=self.http_timeout_seconds)
                        last_http_status = getattr(response, "status_code", None)
                        last_response_text = self._short_response_text(response)

                    if response.status_code == 401:
                        error_msg = self._error_with_http_context("Authentication expired", last_http_status, last_response_text)
                        return SimulationResult(
                            template=template,
                            region=region,
                            settings=settings,
                            success=False,
                            error_message=error_msg,
                            error_classification="simulation_authentication_error",
                            alpha_id=alpha_id,
                            timestamp=time.time(),
                            simulation_url=progress_url,
                            raw_data=self._monitor_raw_summary(
                                progress_url,
                                last_http_status,
                                last_response_text,
                                stale_progress_warning=stale_progress_warning,
                            ),
                        )

                if response.status_code != 200:
                    # Calculate progress based on elapsed time (rough estimate)
                    elapsed = time.time() - start_time
                    estimated_progress = min(90.0, (elapsed / max_wait_time) * 100)
                    if progress_callback:
                        progress_callback(estimated_progress, f"Waiting for response... (HTTP {response.status_code})", "WAITING")
                    time.sleep(self.poll_interval)
                    continue

                data = response.json()
                last_response_data = data if isinstance(data, dict) else None
                status = data.get('status', 'UNKNOWN')
                status = str(status).upper()

                # Calculate elapsed time once
                elapsed = time.time() - start_time

                is_progress_only = (
                    isinstance(data, dict)
                    and "progress" in data
                    and not data.get("status")
                    and not data.get("alpha")
                    and not data.get("alpha_id")
                    and not data.get("alphaId")
                )
                if is_progress_only:
                    self._record_simulation_counter("simulation_progress_only_response")
                    progress_value = data.get("progress")
                    if progress_value != last_progress_value:
                        last_progress_value = progress_value
                        last_progress_change_time = time.time()
                    stale_for = time.time() - last_progress_change_time
                    if stale_for >= self.sim_stale_progress_seconds:
                        stale_progress_warning = True
                        logger.warning(
                            "Simulation progress stale but still within max runtime: simulation_id=%s progress=%s stale_for=%.1fs polls=%d",
                            simulation_id,
                            progress_value,
                            stale_for,
                            poll_count,
                        )

                    status = "PENDING" if elapsed < 30 else "RUNNING"
                    progress_numeric = 0.0
                    if isinstance(progress_value, (int, float)):
                        progress_numeric = float(progress_value)
                        if progress_numeric <= 1.0:
                            progress_numeric *= 100.0
                    progress_percent = max(0.0, min(95.0, progress_numeric or min(95.0, (elapsed / max_wait_time) * 100)))
                    progress_msg = f"Simulation {status.lower()}... ({int(elapsed)}s elapsed)"
                    if current_time := time.time():
                        if current_time - last_progress_warning_time >= self.sim_progress_warning_every and poll_count > 1:
                            logger.debug(
                                "Progress-only simulation response: simulation_id=%s progress=%s status=%s polls=%d elapsed=%.1fs",
                                simulation_id,
                                progress_value,
                                status,
                                poll_count,
                                elapsed,
                            )
                            last_progress_warning_time = current_time

                    if progress_callback and (time.time() - last_progress_update >= 2.0 or status != last_status):
                        progress_callback(progress_percent, progress_msg, status)
                        last_progress_update = time.time()
                    last_status = status
                    time.sleep(self.poll_interval)
                    continue

                # Handle empty or missing status - treat as PENDING if just submitted
                if status == 'UNKNOWN' or not status:
                    # If we just started monitoring (elapsed < 10s), treat as PENDING
                    if elapsed < 10:
                        status = 'PENDING'
                        logger.debug(f"Status missing/unknown in API response, treating as PENDING (elapsed: {elapsed:.1f}s)")
                    else:
                        # Log the actual response for debugging
                        logger.warning(f"Unknown status in API response: {data}")

                # Calculate progress based on status and elapsed time
                if status == 'COMPLETE':
                    progress_percent = 100.0
                    progress_msg = "✅ Simulation complete"
                elif status in ['FAIL', 'FAILED', 'ERROR']:
                    progress_percent = 100.0
                    progress_msg = f"❌ Simulation failed: {data.get('message', 'Unknown error')[:50]}"
                elif status == 'PENDING' or status == 'CREATED' or status == 'SUBMITTED' or status == 'QUEUED':
                    # Treat various "just submitted" statuses as PENDING
                    progress_percent = min(15.0, (elapsed / max_wait_time) * 15)
                    progress_msg = f"⏳ Simulation pending... ({int(elapsed)}s)"
                elif status == 'RUNNING' or status == 'IN_PROGRESS' or status == 'PROCESSING':
                    # Estimate progress: assume simulations take 30-120 seconds typically
                    # Use elapsed time as rough estimate, but show more granular progress
                    base_progress = 15.0  # Start at 15% after submission
                    time_based_progress = min(85.0, (elapsed / max_wait_time) * 70)  # Use 70% of range for time-based
                    progress_percent = min(95.0, base_progress + time_based_progress)
                    progress_msg = f"🔄 Simulation running... ({int(elapsed)}s elapsed)"
                else:
                    # Unknown status, estimate based on time
                    # Log it for debugging but treat as PENDING if early, RUNNING if later
                    if elapsed < 30:
                        # Early stage - treat as PENDING
                        progress_percent = min(15.0, (elapsed / max_wait_time) * 15)
                        progress_msg = f"⏳ Simulation initializing... ({int(elapsed)}s)"
                        logger.debug(f"Unknown status '{status}' treated as PENDING (early stage)")
                    else:
                        # Later stage - treat as RUNNING
                        base_progress = 15.0
                        time_based_progress = min(85.0, (elapsed / max_wait_time) * 70)
                        progress_percent = min(95.0, base_progress + time_based_progress)
                        progress_msg = f"🔄 Simulation in progress... ({int(elapsed)}s)"
                        logger.debug(f"Unknown status '{status}' treated as RUNNING (later stage)")

                # Call progress callback if provided (throttle to every 2 seconds to avoid spam)
                current_time = time.time()
                if progress_callback and (current_time - last_progress_update >= 2.0 or status != last_status):
                    progress_callback(progress_percent, progress_msg, status)
                    last_progress_update = current_time

                # Update last_status for next iteration
                last_status = status

                if status == 'COMPLETE':
                    # Get alpha ID from the simulation response
                    alpha_id = self._extract_alpha_id_from_response(data)
                    if not alpha_id:
                        logger.warning("Completed simulation response did not include alpha id")
                        return self._missing_alpha_result(
                            template,
                            region,
                            settings,
                            simulation_url=progress_url,
                            raw_data=self._monitor_raw_summary(
                                progress_url,
                                last_http_status,
                                last_response_text,
                                data,
                                stale_progress_warning,
                            ),
                        )

                    # Get alpha details from the alpha endpoint
                    if self.template_generator and hasattr(self.template_generator, 'make_api_request'):
                        alpha_response = self.template_generator.make_api_request(
                            'GET',
                            f'https://api.worldquantbrain.com/alphas/{alpha_id}'
                        )
                    else:
                        alpha_response = self.sess.get(
                            f'https://api.worldquantbrain.com/alphas/{alpha_id}',
                            timeout=self.http_timeout_seconds,
                        )
                    alpha_status = getattr(alpha_response, "status_code", None)
                    alpha_text = self._short_response_text(alpha_response)

                    if alpha_response.status_code == 200:
                        alpha_data = alpha_response.json()
                        is_data = alpha_data.get('is', {})

                        # Extract all available data
                        correlations_data = alpha_data.get('correlations', {})
                        power_pool_corr = correlations_data.get('powerPool', {})
                        prod_corr = correlations_data.get('prod', {})
                        checks_data = is_data.get('checks', [])

                        # Calculate additional metrics
                        pnl = is_data.get('pnl', is_data.get('returns', 0.0))  # PnL or returns
                        volatility = is_data.get('volatility', 0.0)
                        max_drawdown = is_data.get('maxDrawdown', is_data.get('drawdown', 0.0))

                        # Store raw data as JSON for future analysis
                        raw_data_json = json.dumps(alpha_data)
                        correlations_json = json.dumps(correlations_data) if correlations_data else ""
                        power_pool_json = json.dumps(power_pool_corr) if power_pool_corr else ""
                        prod_corr_json = json.dumps(prod_corr) if prod_corr else ""
                        checks_json = json.dumps(checks_data) if checks_data else ""

                        # Check for warnings (v2 style: mark warnings as red if no red errors)
                        has_warnings = self._has_warnings_only(checks_data)
                        # If there are warnings but no red errors, mark as failed (red) like v2
                        is_success = not has_warnings
                        warning_message = ""
                        if has_warnings:
                            warning_message = "Alpha has warnings (marked as red per v2 behavior)"

                        return SimulationResult(
                            template=template,
                            region=region,
                            settings=settings,
                            sharpe=is_data.get('sharpe', 0.0),
                            fitness=is_data.get('fitness', 0.0),
                            turnover=is_data.get('turnover', 0.0),
                            returns=is_data.get('returns', 0.0),
                            drawdown=is_data.get('drawdown', 0.0),
                            margin=is_data.get('margin', 0.0),
                            longCount=is_data.get('longCount', 0),
                            shortCount=is_data.get('shortCount', 0),
                            pnl=pnl,
                            volatility=volatility,
                            max_drawdown=max_drawdown,
                            win_rate=is_data.get('winRate', 0.0),
                            avg_return=is_data.get('avgReturn', 0.0),
                            correlations=correlations_json,
                            power_pool_corr=power_pool_json,
                            prod_corr=prod_corr_json,
                            checks=checks_json,
                            success=is_success,
                            error_message=warning_message if has_warnings else "",
                            alpha_id=alpha_id,
                            timestamp=time.time(),
                            simulation_url=progress_url,
                            raw_data=raw_data_json
                        )
                    else:
                        error_msg = self._error_with_http_context(
                            f"Failed to get alpha details: {alpha_response.status_code}",
                            alpha_status,
                            alpha_text,
                        )

                        classification = self._maybe_learn_from_simulation_error(template, error_msg, data)

                        return SimulationResult(
                            template=template,
                            region=region,
                            settings=settings,
                            success=False,
                            error_message=error_msg,
                            error_classification=classification,
                            alpha_id=alpha_id,
                            timestamp=time.time(),
                            simulation_url=progress_url,
                            raw_data=self._monitor_raw_summary(
                                progress_url,
                                alpha_status,
                                alpha_text,
                                data,
                                stale_progress_warning,
                            ),
                        )
                elif status in ['FAIL', 'FAILED', 'ERROR']:
                    error_msg = self._error_with_http_context(
                        data.get('message', 'Unknown error'),
                        last_http_status,
                        last_response_text,
                    )

                    classification = self._maybe_learn_from_simulation_error(template, error_msg, data)

                    return SimulationResult(
                        template=template,
                        region=region,
                        settings=settings,
                        success=False,
                        error_message=error_msg,
                        error_classification=classification,
                        alpha_id=alpha_id,
                        timestamp=time.time(),
                        simulation_url=progress_url,
                        raw_data=self._monitor_raw_summary(
                            progress_url,
                            last_http_status,
                            last_response_text,
                            data,
                            stale_progress_warning,
                        ),
                    )

                # Wait before checking again
                time.sleep(self.poll_interval)

            # Timeout
            self._record_simulation_counter("simulation_runtime_timeout")
            self._record_simulation_counter("simulation_timeout_no_refeed")
            error_msg = self._error_with_http_context(
                "simulation_runtime_timeout",
                last_http_status,
                last_response_text,
            )
            return SimulationResult(
                template=template,
                region=region,
                settings=settings,
                success=False,
                error_message=error_msg,
                error_classification="simulation_runtime_timeout",
                alpha_id=alpha_id,
                timestamp=time.time(),
                simulation_url=progress_url,
                raw_data=self._monitor_raw_summary(
                    progress_url,
                    last_http_status,
                    last_response_text,
                    last_response_data,
                    stale_progress_warning,
                ),
            )
        except Exception as e:
            logger.error(f"Error monitoring simulation {progress_url}: {e}")
            return SimulationResult(
                template=template,
                region=region,
                settings=settings,
                success=False,
                error_message=str(e),
                alpha_id=locals().get("alpha_id", ""),
                timestamp=time.time(),
                simulation_url=progress_url,
                raw_data=self._monitor_raw_summary(
                    progress_url,
                    locals().get("last_http_status", None),
                    locals().get("last_response_text", ""),
                    locals().get("last_response_data", None),
                    locals().get("stale_progress_warning", False),
                ),
            )
        finally:
            self._release_brain_submission(progress_url)

    def _has_warnings_only(self, checks_data: List) -> bool:
        """
        Check if alpha has warnings but no red errors (v2 behavior: mark as red)

        Args:
            checks_data: List of check objects from API

        Returns:
            True if there are warnings but no red errors
        """
        if not checks_data:
            return False

        has_red_error = False
        has_warning = False

        for check in checks_data:
            if isinstance(check, dict):
                # Check for red errors (status: 'ERROR' or 'FAILED' or similar)
                status = check.get('status', '').upper()
                check_type = check.get('type', '').upper()
                severity = check.get('severity', '').upper()

                # Red errors typically have status ERROR, FAILED, or severity ERROR
                if status in ['ERROR', 'FAILED', 'RED'] or severity == 'ERROR':
                    has_red_error = True
                    break

                # Warnings typically have status WARNING, severity WARNING, or type WARNING
                if status == 'WARNING' or severity == 'WARNING' or check_type == 'WARNING':
                    has_warning = True
            elif isinstance(check, str):
                # Handle string format checks
                check_upper = check.upper()
                if 'ERROR' in check_upper or 'FAILED' in check_upper or 'RED' in check_upper:
                    has_red_error = True
                    break
                if 'WARNING' in check_upper:
                    has_warning = True

        # Return True if there are warnings but no red errors (v2 behavior)
        return has_warning and not has_red_error

    def simulate_template_concurrent(
        self,
        template: str,
        region: str,
        settings: SimulationSettings
    ) -> Future:
        """
        Submit and monitor simulation concurrently

        Args:
            template: Alpha expression
            region: Region code
            settings: Simulation settings

        Returns:
            Future object for the simulation
        """
        def run_simulation():
            progress_url = self.submit_simulation(template, region, settings)
            if not progress_url:
                return SimulationResult(
                    template=template,
                    region=region,
                    settings=settings,
                    success=False,
                    error_message="Failed to submit",
                    timestamp=time.time()
                )

            return self.monitor_simulation(progress_url, template, region, settings)

        future = self.executor.submit(run_simulation)
        return future

    def simulate_batch(
        self,
        templates: List[str],
        region: str,
        settings: SimulationSettings
    ) -> List[Future]:
        """
        Submit multiple simulations concurrently

        Args:
            templates: List of alpha expressions
            region: Region code
            settings: Simulation settings

        Returns:
            List of Future objects
        """
        futures = []
        for template in templates:
            future = self.simulate_template_concurrent(template, region, settings)
            futures.append(future)
            time.sleep(0.5)  # Rate limiting

        logger.info(f"Submitted {len(futures)} simulations for region {region}")
        return futures

    def wait_for_results(self, futures: List[Future], timeout: int = 600) -> List[SimulationResult]:
        """
        Wait for simulation results

        Args:
            futures: List of Future objects
            timeout: Maximum wait time

        Returns:
            List of SimulationResult objects
        """
        results = []
        start_time = time.time()

        for future in futures:
            if time.time() - start_time > timeout:
                logger.warning("Timeout waiting for results")
                break

            try:
                result = future.result(timeout=timeout)
                results.append(result)
            except Exception as e:
                logger.error(f"Error getting result: {e}")
                results.append(SimulationResult(
                    template="",
                    region="",
                    settings=SimulationSettings(),
                    success=False,
                    error_message=str(e),
                    timestamp=time.time()
                ))

        return results
