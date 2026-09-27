"""Headless xAI Grok Build CLI backend and LLM backend factory."""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .llm import LLMClient, LLMConfig, LLMError, extract_json

logger = logging.getLogger(__name__)

_AUTH_MESSAGE = "grok CLI is not logged in: run `grok login --device-auth`"
_AUTH_MARKERS = ("login", "sign in", "auth", "unauthorized", "401")
_DISALLOWED_TOOLS = (
    "read_file,grep,list_dir,search_replace,write_file,edit_file,"
    "delete_file,run_terminal_cmd,web_fetch,Agent"
)
_INPUT_KEYS = ("input_tokens", "prompt_tokens", "inputTokens", "promptTokens")
_OUTPUT_KEYS = ("output_tokens", "completion_tokens", "outputTokens", "completionTokens")
_JSON_INSTRUCTION = "Answer with a single JSON object only."
# The CLI is a coding agent; without this it sometimes spends its turns looking for workspace files.
_HEADLESS_NOTE = (
    "Headless request: no tools, files or workspace are available, so do not look for any. "
    "Answer directly from this prompt."
)
_HEALTH_PROMPT = 'Reply with the JSON {"ok": true}'
_BACKENDS = frozenset({"auto", "grok_cli", "openai", "none"})
_TRUE = frozenset({"1", "true", "yes", "y", "on"})
_FALSE = frozenset({"0", "false", "no", "n", "off"})
_WINDOWS_SHIMS = frozenset({".cmd", ".bat"})

Runner = Callable[..., Any]


class GrokAuthError(LLMError):
    """The grok CLI has no usable login."""


@dataclass
class _Audit:
    started_at: str
    prompt: str
    response: str = ""
    exit_code: int | None = None
    attempts: int = 0
    usage: dict[str, Any] | None = None
    duration_s: float = 0.0


def _env_text(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    text = raw.strip()
    return text or None


def _env_float(name: str, default: float) -> float:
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


def _env_int(name: str, default: int, *, minimum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    if value < minimum:
        return default
    return value


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    token = raw.strip().lower()
    if token in _TRUE:
        return True
    if token in _FALSE:
        return False
    return default


def _is_windows() -> bool:
    return os.name == "nt"


def _split_extra(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    text = str(raw).strip()
    if not text:
        return ()
    if _is_windows():
        text = text.replace("\\", "\\\\")
    try:
        return tuple(shlex.split(text, posix=True))
    except ValueError:
        return tuple(text.split())


def _is_executable(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
    except OSError:
        return False
    if _is_windows() and path.suffix.lower() in {".exe", ".cmd", ".bat", ".com"}:
        return True
    if not os.access(path, os.X_OK):
        return False
    try:
        mode = path.stat().st_mode
    except OSError:
        return False
    return bool(mode & 0o111)


def _home_grok_binary() -> str | None:
    base = Path.home() / ".grok" / "bin"
    names = ("grok.exe", "grok.cmd", "grok.bat", "grok") if _is_windows() else ("grok",)
    for name in names:
        candidate = base / name
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return None


def _default_binary() -> str | None:
    explicit = _env_text("WQ_GROK_BIN")
    if explicit is not None:
        return str(Path(explicit).expanduser())
    found = shutil.which("grok")
    if found:
        return found
    return _home_grok_binary()


def _resolve_binary(binary: str | None) -> Path | None:
    if binary is None:
        return None
    text = str(binary).strip()
    if not text:
        return None
    expanded = Path(text).expanduser()
    candidates: list[Path] = []
    if expanded.is_absolute() or expanded.parent != Path("."):
        candidates.append(expanded)
    else:
        found = shutil.which(text)
        if found:
            candidates.append(Path(found))
        candidates.append(expanded)
    for candidate in candidates:
        if not _is_executable(candidate):
            continue
        try:
            return candidate.resolve()
        except OSError:
            return candidate
    return None


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(parts)
    if content is None:
        return ""
    try:
        return json.dumps(content, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(content)


def _render_prompt(messages: Any, *, json_mode: bool) -> str:
    systems: list[str] = []
    conversation: list[str] = []
    if isinstance(messages, (str, bytes)) or not isinstance(messages, (list, tuple)):
        items: list[Any] = []
    else:
        items = list(messages)
    for message in items:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        name = role.strip().lower() if isinstance(role, str) and role.strip() else "user"
        text = _content_text(message.get("content"))
        if name == "system":
            systems.append(text)
        else:
            conversation.append(f"{name.upper()}:\n{text}")
    parts: list[str] = []
    if systems:
        parts.append("SYSTEM INSTRUCTIONS\n" + "\n\n".join(systems))
    if conversation:
        parts.append("\n\n".join(conversation))
    if parts:
        parts.append(_HEADLESS_NOTE)
    if json_mode:
        parts.append(_JSON_INSTRUCTION)
    body = "\n\n".join(parts).strip()
    return f"{body}\n" if body else ""


def _command_argv(binary: Path, args: list[str]) -> list[str]:
    if _is_windows() and binary.suffix.lower() in _WINDOWS_SHIMS:
        comspec = os.environ.get("ComSpec") or os.environ.get("COMSPEC") or "cmd.exe"
        return [comspec, "/d", "/s", "/c", str(binary), *args]
    return [str(binary), *args]


def _child_env() -> dict[str, str]:
    env = {str(key): str(value) for key, value in os.environ.items()}
    env["GROK_DISABLE_AUTOUPDATER"] = "1"
    return env


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _outputs(result: Any) -> tuple[int, str, str]:
    code = getattr(result, "returncode", 1)
    if isinstance(code, bool) or not isinstance(code, int):
        try:
            code = int(code)
        except (TypeError, ValueError):
            code = 1
    return code, _as_text(getattr(result, "stdout", None)), _as_text(getattr(result, "stderr", None))


def _last_json_object(blob: str) -> dict[str, Any] | None:
    if not isinstance(blob, str):
        return None
    text = blob.lstrip("\ufeff").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    decoder = json.JSONDecoder()
    best: dict[str, Any] | None = None
    best_end = -1
    best_span = -1
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            found, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(found, dict):
            continue
        end_at = index + end
        if end_at > best_end or (end_at == best_end and end > best_span):
            best = found
            best_end = end_at
            best_span = end
    return best


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        token = value.strip()
        if not token:
            return None
        try:
            number = float(token)
        except ValueError:
            return None
    else:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _tokens(usage: Any, keys: tuple[str, ...]) -> int:
    if not isinstance(usage, dict):
        return 0
    for key in keys:
        number = _number(usage.get(key))
        if number is not None and number >= 0:
            return int(number)
    return 0


def _cost_usd(payload: dict[str, Any]) -> float:
    sources: list[Any] = [payload]
    usage = payload.get("usage")
    if isinstance(usage, dict):
        sources.append(usage)
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in ("total_cost_usd", "cost_usd"):
            number = _number(source.get(key))
            if number is not None:
                return number
    return 0.0


def _response_text(payload: dict[str, Any]) -> str | None:
    if "structured_output" in payload and payload["structured_output"] is not None:
        try:
            return json.dumps(payload["structured_output"], ensure_ascii=False)
        except (TypeError, ValueError):
            return None
    text = payload.get("text")
    if isinstance(text, str) and text.strip():
        return text
    return None


def _has_json(text: str) -> bool:
    try:
        extract_json(text)
    except LLMError:
        return False
    return True


def _auth_failed(stdout: str, stderr: str) -> bool:
    haystack = f"{stdout}\n{stderr}".casefold()
    return any(marker in haystack for marker in _AUTH_MARKERS)


_SANDBOX_MARKERS = ("sandbox", "bwrap", "bubblewrap", "landlock", "seatbelt")


def _sandbox_failed(stderr: str) -> bool:
    text = stderr.casefold()
    return any(marker in text for marker in _SANDBOX_MARKERS)


def _first_line(text: str, limit: int = 240) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:limit]
    return ""


def _failure_message(code: int, payload: dict[str, Any] | None, stderr: str = "") -> str:
    if code != 0:
        detail = _first_line(stderr)
        return f"grok CLI failed with exit {code}" + (f": {detail}" if detail else "")
    if payload is None:
        return "grok CLI returned unparseable output"
    return "grok CLI returned empty text"


def _retry_limit(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 2
    return max(0, value)


def _parallel_limit(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return 4
    return value


def _call_timeout(configured: Any, override: float | None) -> float:
    chosen = configured if override is None else override
    number = _number(chosen)
    if number is None or number <= 0:
        fallback = _number(configured)
        if fallback is not None and fallback > 0:
            return fallback
        return 900.0
    return number


def _backoff(attempt: int) -> float:
    shift = min(max(attempt, 0) + 1, 16)
    return float(min(60, 2**shift))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cli_args(
    config: GrokCLIConfig,
    *,
    prompt_file: Path,
    work_dir: Path,
    json_schema: dict[str, Any] | None,
) -> list[str]:
    turns = config.max_turns if isinstance(config.max_turns, int) and config.max_turns >= 1 else 4
    effort = config.effort.strip() if isinstance(config.effort, str) and config.effort.strip() else "high"
    args = [
        "--prompt-file",
        str(prompt_file),
        "--cwd",
        str(work_dir),
        "--output-format",
        "json",
        "--no-auto-update",
        "--no-subagents",
        "--max-turns",
        str(turns),
        "--effort",
        effort,
    ]
    sandbox = config.sandbox.strip() if isinstance(config.sandbox, str) else ""
    if sandbox.lower() != "off":
        args.extend(["--sandbox", sandbox or "strict"])
    model = config.model.strip() if isinstance(config.model, str) else ""
    if model:
        args.extend(["-m", model])
    args.extend(["--disallowed-tools", _DISALLOWED_TOOLS])
    if not config.allow_web_search:
        args.append("--disable-web-search")
    if isinstance(json_schema, dict) and config.use_json_schema:
        args.extend(["--json-schema", json.dumps(json_schema, ensure_ascii=False)])
    extra = config.extra_args
    if isinstance(extra, str):
        args.extend(_split_extra(extra))
    elif extra:
        args.extend(str(item) for item in extra)
    return args


@dataclass
class GrokCLIConfig:
    binary: str | None = None
    model: str | None = None
    effort: str = "high"
    sandbox: str = "strict"
    timeout: float = 900.0
    max_parallel: int = 4
    max_turns: int = 4
    allow_web_search: bool = False
    use_json_schema: bool = True
    extra_args: tuple[str, ...] = ()
    max_retries: int = 2
    log_dir: Path | None = None

    @classmethod
    def from_env(cls) -> GrokCLIConfig:
        log_raw = _env_text("WQ_GROK_LOG_DIR")
        return cls(
            binary=_default_binary(),
            model=_env_text("WQ_GROK_MODEL"),
            effort=_env_text("WQ_GROK_EFFORT") or "high",
            sandbox=_env_text("WQ_GROK_SANDBOX") or "strict",
            timeout=_env_float("WQ_GROK_TIMEOUT", 900.0),
            max_parallel=_env_int("WQ_GROK_MAX_PARALLEL", 4, minimum=1),
            max_turns=_env_int("WQ_GROK_MAX_TURNS", 4, minimum=1),
            allow_web_search=_env_bool("WQ_GROK_WEB_SEARCH", False),
            use_json_schema=True,
            extra_args=_split_extra(_env_text("WQ_GROK_EXTRA_ARGS")),
            max_retries=_env_int("WQ_GROK_MAX_RETRIES", 2, minimum=0),
            log_dir=Path(log_raw).expanduser() if log_raw else None,
        )


class GrokCLIBackend:
    """Duck-typed LLM client that runs the grok CLI in headless mode."""

    def __init__(
        self,
        config: GrokCLIConfig,
        *,
        runner: Runner = subprocess.run,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._runner = runner
        self._sleep = sleep
        self._slots = threading.BoundedSemaphore(_parallel_limit(config.max_parallel))
        self._sandbox_disabled = False
        self._lock = threading.Lock()
        self._calls = 0
        self._failures = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._cost_usd = 0.0

    def is_configured(self) -> bool:
        return _resolve_binary(self.config.binary) is not None

    @property
    def usage_totals(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "calls": self._calls,
                "failures": self._failures,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "cost_usd": self._cost_usd,
            }

    def health_check(self, timeout: float = 120) -> tuple[bool, str]:
        try:
            text = self.chat(
                [{"role": "user", "content": _HEALTH_PROMPT}],
                temperature=0,
                max_tokens=64,
                json_mode=True,
                timeout=timeout,
            )
        except LLMError as exc:
            return False, str(exc)
        message = text.strip()
        if not message:
            return False, "grok CLI returned empty text"
        return True, message

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int = 2000,
        json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
        timeout: float | None = None,
        effort: str | None = None,
    ) -> str:
        del temperature, max_tokens
        self._record_call()
        started = time.monotonic()
        prompt = _render_prompt(messages, json_mode=json_mode)
        state = _Audit(started_at=_utc_now(), prompt=prompt)
        prompt_dir: str | None = None
        work_dirs: list[str] = []
        try:
            try:
                binary = _resolve_binary(self.config.binary)
                if binary is None:
                    raise LLMError("grok CLI is not configured")
                prompt_dir = tempfile.mkdtemp(prefix="wq-grok-prompt-")
                prompt_path = Path(prompt_dir) / "prompt.txt"
                prompt_path.write_text(prompt, encoding="utf-8")
                text, usage, cost = self._converse(
                    binary,
                    prompt_path,
                    state,
                    work_dirs,
                    json_schema=json_schema if isinstance(json_schema, dict) else None,
                    timeout=timeout,
                    effort=effort,
                    json_mode=json_mode,
                )
            except LLMError:
                self._record_failure()
                raise
            except Exception as exc:
                self._record_failure()
                raise LLMError(f"grok CLI failed: {type(exc).__name__}") from exc
            else:
                state.response = text
                state.usage = usage
                self._record_success(usage, cost)
                return text
        finally:
            state.duration_s = round(time.monotonic() - started, 6)
            if prompt_dir is not None:
                self._write_audit(state)
                shutil.rmtree(prompt_dir, ignore_errors=True)
            for directory in work_dirs:
                shutil.rmtree(directory, ignore_errors=True)

    def _converse(
        self,
        binary: Path,
        prompt_path: Path,
        state: _Audit,
        work_dirs: list[str],
        *,
        json_schema: dict[str, Any] | None,
        timeout: float | None,
        effort: str | None = None,
        json_mode: bool = False,
    ) -> tuple[str, dict[str, Any] | None, float]:
        retries = _retry_limit(self.config.max_retries)
        call_timeout = _call_timeout(self.config.timeout, timeout)
        last_error = "grok CLI failed"
        base_config = replace(self.config, effort=effort) if isinstance(effort, str) and effort.strip() else self.config
        for attempt in range(retries + 1):
            state.attempts = attempt + 1
            work_dir = tempfile.mkdtemp(prefix="wq-grok-cwd-")
            work_dirs.append(work_dir)
            effective_config = replace(base_config, sandbox="off") if self._sandbox_disabled else base_config
            argv = _command_argv(
                binary,
                _cli_args(
                    effective_config,
                    prompt_file=prompt_path,
                    work_dir=Path(work_dir),
                    json_schema=json_schema,
                ),
            )
            try:
                with self._slots:
                    result = self._runner(
                        argv,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        stdin=subprocess.DEVNULL,
                        cwd=work_dir,
                        env=_child_env(),
                        timeout=call_timeout,
                        check=False,
                        shell=False,
                    )
            except subprocess.TimeoutExpired:
                state.exit_code = None
                last_error = "grok CLI timed out"
            except OSError as exc:
                raise LLMError(f"grok CLI failed to start: {type(exc).__name__}") from exc
            else:
                code, stdout, stderr = _outputs(result)
                state.exit_code = code
                if code != 0 and not self._sandbox_disabled and _sandbox_failed(stderr):
                    self._sandbox_disabled = True
                    logger.warning(
                        "grok sandbox unavailable (%s); continuing without --sandbox "
                        "(empty cwd, file/terminal tools disabled). Install bubblewrap on Linux to re-enable it.",
                        _first_line(stderr),
                    )
                    continue
                if code != 0 and _auth_failed(stdout, stderr):
                    raise GrokAuthError(_AUTH_MESSAGE)
                payload = _last_json_object(stdout) if code == 0 else None
                text = _response_text(payload) if payload is not None else None
                if text is not None and payload is not None and json_mode and not _has_json(text):
                    last_error = f"grok CLI answered without JSON: {_first_line(text, 160)}"
                elif text is not None and payload is not None:
                    usage = payload.get("usage")
                    parsed = usage if isinstance(usage, dict) else None
                    return text, parsed, _cost_usd(payload)
                else:
                    last_error = _failure_message(code, payload, stderr)
            if attempt >= retries:
                break
            self._sleep(_backoff(attempt))
        raise LLMError(last_error)

    def _record_call(self) -> None:
        with self._lock:
            self._calls += 1

    def _record_failure(self) -> None:
        with self._lock:
            self._failures += 1

    def _record_success(self, usage: dict[str, Any] | None, cost: float) -> None:
        with self._lock:
            self._input_tokens += _tokens(usage, _INPUT_KEYS)
            self._output_tokens += _tokens(usage, _OUTPUT_KEYS)
            self._cost_usd += float(cost)

    def _write_audit(self, state: _Audit) -> None:
        directory = self.config.log_dir
        if directory is None:
            return
        try:
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            record = {
                "started_at": state.started_at,
                "duration_s": state.duration_s,
                "prompt_chars": len(state.prompt),
                "prompt": state.prompt,
                "response": state.response,
                "exit_code": state.exit_code,
                "attempts": state.attempts,
                "usage": state.usage,
            }
            target = path / f"grok-{uuid.uuid4().hex}.json"
            target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except (OSError, TypeError, ValueError):
            return


def _selected_kind(kind: str | None) -> str:
    if kind is None:
        raw = os.environ.get("WQ_LLM_BACKEND")
        selected = "auto" if raw is None or not raw.strip() else raw
    else:
        selected = kind
    token = str(selected).strip().lower() or "auto"
    if token not in _BACKENDS:
        raise LLMError(f"unknown LLM backend: {token}")
    return token


def make_backend(kind: str | None = None) -> GrokCLIBackend | LLMClient | None:
    selected = _selected_kind(kind)
    if selected == "none":
        return None
    if selected == "openai":
        return LLMClient(LLMConfig.from_env())
    if selected == "grok_cli":
        return GrokCLIBackend(GrokCLIConfig.from_env())
    grok = GrokCLIBackend(GrokCLIConfig.from_env())
    if grok.is_configured():
        return grok
    client = LLMClient(LLMConfig.from_env())
    if client.is_configured():
        return client
    return None


def describe_backend(backend: Any) -> str:
    if backend is None:
        return "none"
    if isinstance(backend, GrokCLIBackend):
        cfg = backend.config
        model = cfg.model or "default"
        binary = cfg.binary or "missing"
        configured = "true" if backend.is_configured() else "false"
        return (
            f"grok_cli model={model} effort={cfg.effort} sandbox={cfg.sandbox} "
            f"binary={binary} configured={configured}"
        )
    if isinstance(backend, LLMClient):
        cfg = backend.config
        configured = "true" if backend.is_configured() else "false"
        return f"openai model={cfg.model or ''} base_url={cfg.base_url or ''} configured={configured}"
    return type(backend).__name__


__all__ = [
    "GrokAuthError",
    "GrokCLIBackend",
    "GrokCLIConfig",
    "describe_backend",
    "make_backend",
]
