import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from generation_two.brain_miner import llm_backends
from generation_two.brain_miner.llm import LLMClient, LLMError
from generation_two.brain_miner.llm_backends import (
    GrokAuthError,
    GrokCLIBackend,
    GrokCLIConfig,
    describe_backend,
    make_backend,
)

_ENV_KEYS = (
    "WQ_GROK_BIN",
    "WQ_GROK_MODEL",
    "WQ_GROK_EFFORT",
    "WQ_GROK_SANDBOX",
    "WQ_GROK_TIMEOUT",
    "WQ_GROK_MAX_PARALLEL",
    "WQ_GROK_MAX_TURNS",
    "WQ_GROK_MAX_RETRIES",
    "WQ_GROK_WEB_SEARCH",
    "WQ_GROK_EXTRA_ARGS",
    "WQ_GROK_LOG_DIR",
    "WQ_LLM_BACKEND",
    "WQ_LLM_BASE_URL",
    "WQ_LLM_API_KEY",
    "WQ_LLM_MODEL",
    "WQ_LLM_TIMEOUT",
    "WQ_FAKE_GROK_MODE",
    "WQ_FAKE_GROK_PLAN",
    "WQ_FAKE_GROK_SLEEP",
    "WQ_FAKE_GROK_LOG",
    "WQ_FAKE_GROK_COUNTER",
    "WQ_AUDIT_CANARY",
    "GROK_DISABLE_AUTOUPDATER",
)
_DISALLOWED = (
    "read_file,grep,list_dir,search_replace,write_file,edit_file,"
    "delete_file,run_terminal_cmd,web_fetch,Agent"
)
_AUTH_MESSAGE = "grok CLI is not logged in: run `grok login --device-auth`"
_REPO = Path(__file__).resolve().parents[2]

_FAKE_GROK = """
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def _file_lock(path):
    lock = Path(str(path) + ".lock")
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.close(fd)
            break
        except FileExistsError:
            try:
                age = time.time() - lock.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > 2:
                try:
                    lock.unlink()
                except FileNotFoundError:
                    pass
                continue
            time.sleep(0.002)
    try:
        yield
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def _flag(args, name):
    if name not in args:
        return ""
    index = args.index(name)
    if index + 1 >= len(args):
        return ""
    return args[index + 1]


def _next_mode():
    plan = os.environ.get("WQ_FAKE_GROK_PLAN")
    if not plan:
        return os.environ.get("WQ_FAKE_GROK_MODE", "ok")
    path = Path(plan)
    with _file_lock(path):
        raw = path.read_text(encoding="utf-8") if path.exists() else "[]"
        modes = json.loads(raw)
        if not isinstance(modes, list) or not modes:
            return "ok"
        mode = str(modes.pop(0))
        path.write_text(json.dumps(modes), encoding="utf-8")
        return mode


def _append_log(record):
    target = os.environ.get("WQ_FAKE_GROK_LOG")
    if not target:
        return
    path = Path(target)
    with _file_lock(path):
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\\n")
            handle.flush()
            os.fsync(handle.fileno())


def _bump(path, delta):
    with _file_lock(path):
        current = peak = 0
        if path.exists():
            parts = path.read_text(encoding="utf-8").split()
            if len(parts) >= 2:
                current = int(parts[0])
                peak = int(parts[1])
        current += delta
        peak = max(peak, current)
        path.write_text(f"{current} {peak}\\n", encoding="utf-8")


def _payload(prompt, args):
    body = {
        "text": json.dumps({"prompt_chars": len(prompt), "ok": True}),
        "stopReason": "end_turn",
        "sessionId": "fake-session",
        "requestId": "fake-request",
        "usage": {"input_tokens": 11, "output_tokens": 7},
        "total_cost_usd": 0.5,
    }
    if "--json-schema" in args:
        body["structured_output"] = {"ok": True, "prompt_chars": len(prompt)}
        body["text"] = "not-the-structured-output"
    return body


def _emit(mode, prompt, args):
    if mode == "auth":
        sys.stdout.write("authentication failed\\n")
        sys.stderr.write("please login -- unauthorized 401 sign in\\n")
        return 1
    if mode == "fail":
        sys.stderr.write("runtime error\\n")
        return 1
    if mode == "sandbox" and "--sandbox" in args:
        sys.stderr.write("error: this sandbox could not enforce its deny list on Linux: bwrap exec failed: No such file or directory\\n")
        return 1
    if mode == "garbage":
        sys.stdout.write("this is not json\\n")
        return 0
    if mode == "empty":
        sys.stdout.write(json.dumps({"text": "   ", "usage": {"input_tokens": 1, "output_tokens": 1}}) + "\\n")
        return 0
    if mode == "prose":
        text = "I'll check the workspace for annotation conventions first."
        sys.stdout.write(json.dumps({"text": text, "usage": {"input_tokens": 3, "output_tokens": 2}}) + "\\n")
        return 0
    payload = _payload(prompt, args)
    if mode == "extra":
        sys.stdout.write("note: headless run\\n")
        sys.stdout.write("not-json {\\n")
        sys.stdout.write(json.dumps(payload) + "\\n")
        return 0
    if mode == "pretty":
        sys.stdout.write("diagnostic preamble\\n")
        sys.stdout.write(json.dumps(payload, indent=2) + "\\n")
        return 0
    sys.stdout.write(json.dumps(payload) + "\\n")
    return 0


def main():
    args = sys.argv[1:]
    mode = _next_mode()
    prompt_file = _flag(args, "--prompt-file")
    prompt = ""
    if prompt_file:
        prompt = Path(prompt_file).read_text(encoding="utf-8")
    _append_log(
        {
            "argv": args,
            "getcwd": os.getcwd(),
            "cwd_arg": _flag(args, "--cwd"),
            "cwd_entries": sorted(os.listdir()),
            "prompt_file": prompt_file,
            "prompt": prompt,
            "autoupdate": os.environ.get("GROK_DISABLE_AUTOUPDATER"),
            "canary_present": bool(os.environ.get("WQ_AUDIT_CANARY")),
        }
    )
    counter = os.environ.get("WQ_FAKE_GROK_COUNTER")
    counter_path = Path(counter) if counter else None
    if counter_path is not None:
        _bump(counter_path, 1)
    sleep_s = float(os.environ.get("WQ_FAKE_GROK_SLEEP") or 0)
    try:
        if mode == "timeout":
            time.sleep(sleep_s if sleep_s > 0 else 30)
        elif sleep_s > 0:
            time.sleep(sleep_s)
        return _emit(mode, prompt, args)
    finally:
        if counter_path is not None:
            _bump(counter_path, -1)


if __name__ == "__main__":
    raise SystemExit(main())
"""


def _clear_env(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _hide_real_grok(monkeypatch):
    monkeypatch.setattr(llm_backends.shutil, "which", lambda name: None)
    monkeypatch.setattr(llm_backends, "_home_grok_binary", lambda: None)


def install_fake_grok(directory: Path) -> Path:
    script = directory / "fake_grok.py"
    script.write_text(_FAKE_GROK, encoding="utf-8")
    launcher = directory / "grok"
    launcher.write_text(
        f"#!{sys.executable}\n"
        "import runpy\n"
        "from pathlib import Path\n"
        "runpy.run_path(str(Path(__file__).resolve().with_name('fake_grok.py')), run_name='__main__')\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return launcher


def _touch_exec(directory: Path, name: str = "grok") -> Path:
    path = directory / name
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _assert_isolated(records: list[dict]) -> None:
    assert records
    for record in records:
        cwd = Path(record["getcwd"]).resolve()
        prompt = Path(record["prompt_file"])
        assert record["getcwd"] == record["cwd_arg"]
        assert record["cwd_entries"] == []
        assert cwd != _REPO
        assert _REPO not in cwd.parents
        assert prompt.resolve().parent != cwd
        assert not cwd.exists()
        assert not prompt.exists()
        assert not prompt.parent.exists()
        assert record["autoupdate"] == "1"


def _messages():
    return [
        {"role": "user", "content": "user-body café"},
        {"role": "system", "content": "system-one"},
        {"role": "system", "content": "system-two"},
        {"role": "assistant", "content": "assistant-body"},
    ]


def test_module_never_uses_shell():
    source = Path(llm_backends.__file__).read_text(encoding="utf-8")
    assert "shell=True" not in source
    assert "shell = True" not in source
    assert "auth.json" not in source


def test_config_defaults_and_from_env(monkeypatch, tmp_path):
    cfg = GrokCLIConfig()
    assert cfg.binary is None
    assert cfg.model is None
    assert cfg.effort == "high"
    assert cfg.sandbox == "strict"
    assert cfg.timeout == 900.0
    assert cfg.max_parallel == 4
    assert cfg.max_turns == 4
    assert cfg.allow_web_search is False
    assert cfg.use_json_schema is True
    assert cfg.extra_args == ()
    assert cfg.max_retries == 2
    assert cfg.log_dir is None

    _clear_env(monkeypatch)
    _hide_real_grok(monkeypatch)
    hidden = GrokCLIConfig.from_env()
    assert hidden.binary is None
    assert hidden.effort == "high"
    assert hidden.sandbox == "strict"
    assert hidden.timeout == 900.0
    assert hidden.max_parallel == 4
    assert hidden.max_retries == 2
    assert not GrokCLIBackend(hidden).is_configured()

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("WQ_GROK_BIN", "  ~/custom-grok  ")
    monkeypatch.setenv("WQ_GROK_MODEL", "  grok-4  ")
    monkeypatch.setenv("WQ_GROK_EFFORT", "  low  ")
    monkeypatch.setenv("WQ_GROK_SANDBOX", "  off  ")
    monkeypatch.setenv("WQ_GROK_TIMEOUT", "nope")
    monkeypatch.setenv("WQ_GROK_MAX_PARALLEL", "0")
    monkeypatch.setenv("WQ_GROK_MAX_TURNS", "6")
    monkeypatch.setenv("WQ_GROK_MAX_RETRIES", "0")
    monkeypatch.setenv("WQ_GROK_WEB_SEARCH", " YES ")
    monkeypatch.setenv("WQ_GROK_EXTRA_ARGS", '--foo "bar baz" --flag')
    monkeypatch.setenv("WQ_GROK_LOG_DIR", str(tmp_path / "logs"))
    cfg = GrokCLIConfig.from_env()
    assert cfg.binary == str(tmp_path / "custom-grok")
    assert cfg.model == "grok-4"
    assert cfg.effort == "low"
    assert cfg.sandbox == "off"
    assert cfg.timeout == 900.0
    assert cfg.max_parallel == 4
    assert cfg.max_turns == 6
    assert cfg.max_retries == 0
    assert cfg.allow_web_search is True
    assert cfg.extra_args == ("--foo", "bar baz", "--flag")
    assert cfg.log_dir == Path(tmp_path / "logs")

    monkeypatch.setattr(llm_backends, "_is_windows", lambda: True)
    monkeypatch.setenv("WQ_GROK_EXTRA_ARGS", r'C:\grok\grok.exe --foo "bar baz"')
    assert GrokCLIConfig.from_env().extra_args == (r"C:\grok\grok.exe", "--foo", "bar baz")


def test_binary_resolution_order(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    calls = []

    def which(name):
        calls.append(name)
        return str(tmp_path / "from-which")

    monkeypatch.setattr(llm_backends.shutil, "which", which)
    monkeypatch.setattr(llm_backends, "_home_grok_binary", lambda: str(tmp_path / "from-home"))
    monkeypatch.setenv("WQ_GROK_BIN", "  /explicit/grok  ")
    assert GrokCLIConfig.from_env().binary == "/explicit/grok"
    assert calls == []

    monkeypatch.delenv("WQ_GROK_BIN")
    assert GrokCLIConfig.from_env().binary == str(tmp_path / "from-which")
    assert calls == ["grok"]

    monkeypatch.setattr(llm_backends.shutil, "which", lambda name: None)
    assert GrokCLIConfig.from_env().binary == str(tmp_path / "from-home")


def test_home_grok_binary_uses_stat_only(monkeypatch, tmp_path):
    monkeypatch.setattr(llm_backends.Path, "home", lambda: tmp_path)
    assert llm_backends._home_grok_binary() is None
    binary = tmp_path / ".grok" / "bin" / "grok"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o644)
    assert llm_backends._home_grok_binary() == str(binary)
    assert binary.read_text(encoding="utf-8").startswith("#!")


def test_is_configured_requires_executable_bit(tmp_path):
    missing = GrokCLIBackend(GrokCLIConfig(binary=str(tmp_path / "missing")))
    assert missing.is_configured() is False
    plain = tmp_path / "grok"
    plain.write_text("not executable", encoding="utf-8")
    plain.chmod(0o644)
    assert stat.S_IXUSR & plain.stat().st_mode == 0
    assert GrokCLIBackend(GrokCLIConfig(binary=str(plain))).is_configured() is False
    plain.chmod(0o755)
    assert GrokCLIBackend(GrokCLIConfig(binary=str(plain))).is_configured() is True
    directory = tmp_path / "dir"
    directory.mkdir()
    assert GrokCLIBackend(GrokCLIConfig(binary=str(directory))).is_configured() is False


def test_chat_flags_prompt_isolated_cwd_and_cleanup(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    monkeypatch.setenv("WQ_AUDIT_CANARY", "CANARY-DO-NOT-LOG-9f3a2c")
    backend = GrokCLIBackend(
        GrokCLIConfig(binary=str(binary), model="grok-test", max_retries=0, timeout=30),
    )
    result = backend.chat(_messages(), temperature=0.2, max_tokens=321)
    records = _read_log(log)
    _assert_isolated(records)
    record = records[0]
    argv = record["argv"]
    assert argv[0] == "--prompt-file"
    assert argv[2] == "--cwd"
    assert Path(argv[1]).is_absolute()
    assert Path(argv[3]).is_absolute()
    assert argv[4:] == [
        "--output-format",
        "json",
        "--no-auto-update",
        "--no-subagents",
        "--max-turns",
        "4",
        "--effort",
        "high",
        "--sandbox",
        "strict",
        "-m",
        "grok-test",
        "--disallowed-tools",
        _DISALLOWED,
        "--disable-web-search",
    ]
    prompt = record["prompt"]
    assert prompt.index("SYSTEM INSTRUCTIONS") < prompt.index("system-one")
    assert prompt.index("system-one") < prompt.index("system-two")
    assert prompt.index("system-two") < prompt.index("USER:")
    assert prompt.index("USER:") < prompt.index("user-body café")
    assert prompt.index("user-body café") < prompt.index("ASSISTANT:")
    assert prompt.index("ASSISTANT:") < prompt.index("assistant-body")
    assert prompt.strip().endswith("Answer with a single JSON object only.")
    body = json.loads(result)
    assert body == {"prompt_chars": len(prompt), "ok": True}
    assert record["canary_present"] is True
    assert backend.usage_totals == {
        "calls": 1,
        "failures": 0,
        "input_tokens": 11,
        "output_tokens": 7,
        "cost_usd": 0.5,
    }


def test_sandbox_off_web_search_and_extra_args(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    backend = GrokCLIBackend(
        GrokCLIConfig(
            binary=str(binary),
            model=None,
            effort="low",
            sandbox="off",
            max_turns=6,
            allow_web_search=True,
            extra_args=("--marker-extra", "zed"),
            max_retries=0,
        )
    )
    backend.chat([{"role": "user", "content": "plain"}], json_mode=False)
    record = _read_log(log)[0]
    _assert_isolated([record])
    assert record["argv"][4:] == [
        "--output-format",
        "json",
        "--no-auto-update",
        "--no-subagents",
        "--max-turns",
        "6",
        "--effort",
        "low",
        "--disallowed-tools",
        _DISALLOWED,
        "--marker-extra",
        "zed",
    ]
    assert "--sandbox" not in record["argv"]
    assert "-m" not in record["argv"]
    assert "--disable-web-search" not in record["argv"]
    assert "Answer with a single JSON object only." not in record["prompt"]
    assert "USER:\nplain" in record["prompt"]


def test_json_schema_returns_structured_output(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    backend = GrokCLIBackend(GrokCLIConfig(binary=str(binary), model="grok-test", max_retries=0))
    result = backend.chat([{"role": "user", "content": "schema"}], json_schema=schema)
    record = _read_log(log)[0]
    argv = record["argv"]
    assert "--output-format" in argv
    raw_schema = argv[argv.index("--json-schema") + 1]
    assert json.loads(raw_schema) == schema
    assert raw_schema == json.dumps(schema, ensure_ascii=False)
    assert json.loads(result) == {"ok": True, "prompt_chars": len(record["prompt"])}
    assert result != "not-the-structured-output"

    disabled = GrokCLIBackend(
        GrokCLIConfig(binary=str(binary), model="grok-test", use_json_schema=False, max_retries=0)
    )
    log.unlink()
    text = disabled.chat([{"role": "user", "content": "schema"}], json_schema=schema)
    second = _read_log(log)[0]
    assert "--json-schema" not in second["argv"]
    assert json.loads(text)["ok"] is True


def test_extra_lines_and_pretty_json(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(["extra", "pretty"]), encoding="utf-8")
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    monkeypatch.setenv("WQ_FAKE_GROK_PLAN", str(plan))
    backend = GrokCLIBackend(GrokCLIConfig(binary=str(binary), max_retries=0))
    first = json.loads(backend.chat([{"role": "user", "content": "one"}]))
    second = json.loads(backend.chat([{"role": "user", "content": "two-longer"}]))
    assert first["ok"] is True and second["ok"] is True
    assert first["prompt_chars"] != second["prompt_chars"]


def test_json_mode_retries_prose_without_json(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(["prose", "ok", "prose"]), encoding="utf-8")
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    monkeypatch.setenv("WQ_FAKE_GROK_PLAN", str(plan))
    sleeps = []
    backend = GrokCLIBackend(GrokCLIConfig(binary=str(binary), max_retries=2), sleep=sleeps.append)
    result = json.loads(backend.chat([{"role": "user", "content": "annotate"}]))
    assert result["ok"] is True
    assert sleeps == [2.0]
    assert len(_read_log(log)) == 2
    assert "no tools, files or workspace" in _read_log(log)[0]["prompt"]

    plain = backend.chat([{"role": "user", "content": "chat"}], json_mode=False)
    assert plain == "I'll check the workspace for annotation conventions first."
    assert len(_read_log(log)) == 3

    plan.write_text(json.dumps(["prose"]), encoding="utf-8")
    strict = GrokCLIBackend(GrokCLIConfig(binary=str(binary), max_retries=0), sleep=sleeps.append)
    with pytest.raises(LLMError, match="without JSON: I'll check the workspace"):
        strict.chat([{"role": "user", "content": "annotate"}])


def test_retries_backoff_then_success(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(["fail", "fail", "ok"]), encoding="utf-8")
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    monkeypatch.setenv("WQ_FAKE_GROK_PLAN", str(plan))
    sleeps = []
    audit = tmp_path / "audit"
    backend = GrokCLIBackend(
        GrokCLIConfig(binary=str(binary), max_retries=2, log_dir=audit),
        sleep=sleeps.append,
    )
    result = json.loads(backend.chat([{"role": "user", "content": "retry"}]))
    assert result["ok"] is True
    assert sleeps == [2.0, 4.0]
    assert len(_read_log(log)) == 3
    assert json.loads(plan.read_text(encoding="utf-8")) == []
    _assert_isolated(_read_log(log))
    saved = list(audit.glob("*.json"))
    assert len(saved) == 1
    record = json.loads(saved[0].read_text(encoding="utf-8"))
    assert record["attempts"] == 3
    assert record["exit_code"] == 0
    assert json.loads(record["response"])["ok"] is True
    assert backend.usage_totals["calls"] == 1
    assert backend.usage_totals["failures"] == 0
    assert backend.usage_totals["input_tokens"] == 11
    assert backend.usage_totals["cost_usd"] == 0.5


def test_empty_and_unparseable_output_retry(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    for mode, message in (("empty", "empty text"), ("garbage", "unparseable")):
        plan = tmp_path / f"{mode}.json"
        plan.write_text(json.dumps([mode, "ok"]), encoding="utf-8")
        monkeypatch.setenv("WQ_FAKE_GROK_PLAN", str(plan))
        sleeps = []
        backend = GrokCLIBackend(GrokCLIConfig(binary=str(binary), max_retries=2), sleep=sleeps.append)
        assert json.loads(backend.chat([{"role": "user", "content": mode}]))["ok"] is True
        assert sleeps == [2.0]
        if log.exists():
            log.unlink()

        monkeypatch.setenv("WQ_FAKE_GROK_MODE", mode)
        monkeypatch.delenv("WQ_FAKE_GROK_PLAN", raising=False)
        sleeps.clear()
        once = GrokCLIBackend(GrokCLIConfig(binary=str(binary), max_retries=0), sleep=sleeps.append)
        with pytest.raises(LLMError) as raised:
            once.chat([{"role": "user", "content": mode}])
        assert message in str(raised.value)
        assert sleeps == []
        assert once.usage_totals["failures"] == 1


def test_auth_error_is_not_retried(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(["auth", "ok"]), encoding="utf-8")
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    monkeypatch.setenv("WQ_FAKE_GROK_PLAN", str(plan))
    sleeps = []
    audit = tmp_path / "audit"
    backend = GrokCLIBackend(
        GrokCLIConfig(binary=str(binary), max_retries=5, log_dir=audit),
        sleep=sleeps.append,
    )
    with pytest.raises(GrokAuthError) as raised:
        backend.chat([{"role": "user", "content": "hi"}])
    assert isinstance(raised.value, LLMError)
    assert str(raised.value) == _AUTH_MESSAGE
    assert sleeps == []
    assert len(_read_log(log)) == 1
    assert json.loads(plan.read_text(encoding="utf-8")) == ["ok"]
    _assert_isolated(_read_log(log))
    record = json.loads(next(audit.glob("*.json")).read_text(encoding="utf-8"))
    assert record["attempts"] == 1
    assert record["exit_code"] == 1
    assert record["response"] == ""
    assert record["usage"] is None
    assert backend.usage_totals["calls"] == 1
    assert backend.usage_totals["failures"] == 1
    assert backend.usage_totals["input_tokens"] == 0


def test_timeout_is_retried_then_llmerror(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    monkeypatch.setenv("WQ_FAKE_GROK_MODE", "timeout")
    monkeypatch.setenv("WQ_FAKE_GROK_SLEEP", "5")
    sleeps = []
    audit = tmp_path / "audit"
    backend = GrokCLIBackend(
        GrokCLIConfig(binary=str(binary), timeout=30, max_retries=2, log_dir=audit),
        sleep=sleeps.append,
    )
    with pytest.raises(LLMError) as raised:
        backend.chat([{"role": "user", "content": "slow"}], timeout=0.5)
    assert not isinstance(raised.value, GrokAuthError)
    assert str(raised.value) == "grok CLI timed out"
    assert sleeps == [2.0, 4.0]
    records = _read_log(log)
    assert len(records) == 3
    _assert_isolated(records)
    saved = json.loads(next(audit.glob("*.json")).read_text(encoding="utf-8"))
    assert saved["attempts"] == 3
    assert saved["exit_code"] is None
    assert saved["response"] == ""
    assert backend.usage_totals["failures"] == 1


def test_exit_zero_login_word_is_not_auth(tmp_path):
    binary = _touch_exec(tmp_path)
    seen = {}

    def runner(args, **kwargs):
        prompt = Path(args[args.index("--prompt-file") + 1])
        seen["prompt_path"] = prompt
        seen["cwd"] = Path(kwargs["cwd"])
        seen["shell"] = kwargs["shell"]
        seen["args_type"] = type(args)
        seen["env_is_copy"] = kwargs["env"] is not os.environ
        seen["autoupdate"] = kwargs["env"].get("GROK_DISABLE_AUTOUPDATER")
        assert prompt.read_text(encoding="utf-8")
        return subprocess.CompletedProcess(
            args,
            0,
            stdout=json.dumps({"text": "please login later"}),
            stderr="",
        )

    sleeps = []
    backend = GrokCLIBackend(GrokCLIConfig(binary=str(binary), max_retries=3), runner=runner, sleep=sleeps.append)
    assert backend.chat([{"role": "user", "content": "hi"}], json_mode=False) == "please login later"
    assert sleeps == []
    assert seen["shell"] is False
    assert seen["args_type"] is list
    assert seen["env_is_copy"] is True
    assert seen["autoupdate"] == "1"
    assert not seen["prompt_path"].exists()
    assert not seen["prompt_path"].parent.exists()
    assert not seen["cwd"].exists()
    assert _REPO not in seen["cwd"].parents


def test_usage_token_aliases(tmp_path):
    binary = _touch_exec(tmp_path)
    payloads = [
        {
            "text": "ok",
            "usage": {
                "prompt_tokens": 5,
                "input_tokens": 2,
                "completion_tokens": 9,
                "output_tokens": 3,
            },
            "total_cost_usd": 1.25,
        },
        {"text": "plain"},
    ]

    def runner(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(payloads.pop(0)), stderr="")

    backend = GrokCLIBackend(GrokCLIConfig(binary=str(binary), max_retries=0), runner=runner, sleep=lambda _s: None)
    assert backend.chat([{"role": "user", "content": "a"}], json_mode=False) == "ok"
    assert backend.chat([{"role": "user", "content": "b"}], json_mode=False) == "plain"
    totals = backend.usage_totals
    totals["calls"] = 999
    assert backend.usage_totals == {
        "calls": 2,
        "failures": 0,
        "input_tokens": 2,
        "output_tokens": 3,
        "cost_usd": 1.25,
    }


def test_windows_cmd_and_exe_argv(monkeypatch, tmp_path):
    monkeypatch.setattr(llm_backends, "_is_windows", lambda: True)
    monkeypatch.setenv("ComSpec", r"C:\Windows\System32\cmd.exe")
    seen = []

    def runner(args, **kwargs):
        seen.append((list(args), kwargs.get("shell")))
        return subprocess.CompletedProcess(args, 0, stdout='{"text": "ok"}', stderr="")

    cmd = tmp_path / "grok.cmd"
    cmd.write_text("@echo off\r\n", encoding="utf-8")
    exe = tmp_path / "grok.exe"
    exe.write_text("", encoding="utf-8")
    for binary in (cmd, exe):
        backend = GrokCLIBackend(
            GrokCLIConfig(binary=str(binary), max_retries=0),
            runner=runner,
            sleep=lambda _s: None,
        )
        assert backend.is_configured() is True
        assert backend.chat([{"role": "user", "content": "hi"}], json_mode=False) == "ok"
    cmd_args, cmd_shell = seen[0]
    exe_args, exe_shell = seen[1]
    assert cmd_shell is False and exe_shell is False
    assert cmd_args[:4] == [r"C:\Windows\System32\cmd.exe", "/d", "/s", "/c"]
    assert Path(cmd_args[4]) == cmd.resolve()
    assert "--prompt-file" in cmd_args
    assert exe_args[0] == str(exe.resolve())
    assert exe_args[1] == "--prompt-file"
    assert "cmd.exe" not in exe_args[0].lower()


def test_semaphore_limits_concurrency(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    counter = tmp_path / "counter.txt"
    monkeypatch.setenv("WQ_FAKE_GROK_MODE", "ok")
    monkeypatch.setenv("WQ_FAKE_GROK_SLEEP", "0.4")
    monkeypatch.setenv("WQ_FAKE_GROK_COUNTER", str(counter))
    backend = GrokCLIBackend(GrokCLIConfig(binary=str(binary), max_parallel=2, max_retries=0, timeout=30))
    assert type(backend._slots) is threading.BoundedSemaphore
    barrier = threading.Barrier(6)
    results = []
    errors = []
    gate = threading.Lock()

    def worker():
        try:
            barrier.wait(10)
            text = backend.chat([{"role": "user", "content": "ping"}], json_mode=False)
        except Exception as exc:
            errors.append(exc)
            return
        with gate:
            results.append(text)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
        assert not thread.is_alive()
    assert errors == []
    assert len(results) == 6
    assert all(json.loads(item)["ok"] is True for item in results)
    current, peak = (int(part) for part in counter.read_text(encoding="utf-8").split())
    assert current == 0
    assert peak == 2
    assert backend.usage_totals == {
        "calls": 6,
        "failures": 0,
        "input_tokens": 66,
        "output_tokens": 42,
        "cost_usd": 3.0,
    }


def test_audit_log_omits_environment(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    audit = tmp_path / "audit"
    canary = "CANARY-DO-NOT-LOG-9f3a2c"
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    monkeypatch.setenv("WQ_AUDIT_CANARY", canary)
    monkeypatch.setenv("XAI_API_KEY", "xai-super-secret")
    backend = GrokCLIBackend(
        GrokCLIConfig(binary=str(binary), model="grok-test", max_retries=0, log_dir=audit)
    )
    text = backend.chat([{"role": "user", "content": "audit me"}])
    files = list(audit.glob("*.json"))
    assert len(files) == 1
    raw = files[0].read_text(encoding="utf-8")
    record = json.loads(raw)
    assert set(record) == {
        "started_at",
        "duration_s",
        "prompt_chars",
        "prompt",
        "response",
        "exit_code",
        "attempts",
        "usage",
    }
    assert record["prompt_chars"] == len(record["prompt"])
    assert record["response"] == text
    assert record["exit_code"] == 0
    assert record["attempts"] == 1
    assert record["usage"] == {"input_tokens": 11, "output_tokens": 7}
    assert record["duration_s"] >= 0
    assert record["started_at"].endswith("+00:00")
    assert "SYSTEM INSTRUCTIONS" not in record["prompt"]
    assert "audit me" in record["prompt"]
    assert canary not in raw
    assert "WQ_AUDIT_CANARY" not in raw
    assert "xai-super-secret" not in raw
    assert "XAI_API_KEY" not in raw
    assert "GROK_DISABLE_AUTOUPDATER" not in raw
    assert _read_log(log)[0]["canary_present"] is True


def test_not_configured_chat_and_health():
    backend = GrokCLIBackend(GrokCLIConfig(binary=None))
    with pytest.raises(LLMError) as raised:
        backend.chat([{"role": "user", "content": "x"}])
    assert "not configured" in str(raised.value)
    ok, message = backend.health_check()
    assert ok is False
    assert "not configured" in message
    assert backend.usage_totals["calls"] == 2
    assert backend.usage_totals["failures"] == 2


def test_health_check_ok_and_fail(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    healthy = GrokCLIBackend(GrokCLIConfig(binary=str(binary), max_retries=0, timeout=30))
    ok, message = healthy.health_check(timeout=10)
    assert ok is True
    assert "ok" in message.lower()
    prompt = _read_log(log)[0]["prompt"]
    assert 'Reply with the JSON {"ok": true}' in prompt
    assert "Answer with a single JSON object only." in prompt

    log.unlink()
    monkeypatch.setenv("WQ_FAKE_GROK_MODE", "auth")
    sleeps = []
    sick = GrokCLIBackend(
        GrokCLIConfig(binary=str(binary), max_retries=4),
        sleep=sleeps.append,
    )
    ok, message = sick.health_check(timeout=10)
    assert ok is False
    assert message == _AUTH_MESSAGE
    assert sleeps == []
    assert len(_read_log(log)) == 1


def test_make_backend_selection(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    _hide_real_grok(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    monkeypatch.setenv("WQ_GROK_BIN", str(binary))
    monkeypatch.setenv("WQ_LLM_BACKEND", "auto")
    monkeypatch.setenv("WQ_LLM_BASE_URL", "https://llm.example/v1")
    monkeypatch.setenv("WQ_LLM_API_KEY", "sk-super-secret")
    monkeypatch.setenv("WQ_LLM_MODEL", "test-model")
    monkeypatch.setenv("XAI_API_KEY", "xai-super-secret")
    chosen = make_backend()
    assert isinstance(chosen, GrokCLIBackend)
    assert chosen.is_configured() is True
    assert not log.exists()
    text = describe_backend(chosen)
    assert text.startswith("grok_cli ")
    assert "configured=true" in text
    assert "sk-super-secret" not in text
    assert "xai-super-secret" not in text

    monkeypatch.delenv("WQ_GROK_BIN")
    fallback = make_backend("auto")
    assert isinstance(fallback, LLMClient)
    described = describe_backend(fallback)
    assert described == "openai model=test-model base_url=https://llm.example/v1 configured=true"
    assert "sk-super-secret" not in described

    monkeypatch.delenv("WQ_LLM_BASE_URL")
    monkeypatch.delenv("WQ_LLM_API_KEY")
    monkeypatch.delenv("WQ_LLM_MODEL")
    assert make_backend("auto") is None
    assert describe_backend(None) == "none"

    missing = make_backend("grok_cli")
    assert isinstance(missing, GrokCLIBackend)
    assert missing.is_configured() is False
    assert "configured=false" in describe_backend(missing)
    assert "sk-super-secret" not in describe_backend(missing)

    monkeypatch.setenv("WQ_LLM_BACKEND", "none")
    assert make_backend() is None
    assert isinstance(make_backend("openai"), LLMClient)
    monkeypatch.setenv("WQ_LLM_BACKEND", "NONE")
    assert make_backend() is None
    monkeypatch.setenv("WQ_LLM_BACKEND", " GROK_CLI ")
    assert isinstance(make_backend(), GrokCLIBackend)
    with pytest.raises(LLMError):
        make_backend("grok")


def test_describe_backend_unconfigured_openai_omits_key(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("WQ_LLM_API_KEY", "sk-super-secret")
    client = make_backend("openai")
    assert isinstance(client, LLMClient)
    assert client.is_configured() is False
    text = describe_backend(client)
    assert text == "openai model= base_url= configured=false"
    assert "sk-super-secret" not in text


def test_sandbox_failure_falls_back_once_and_reports_stderr(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    monkeypatch.setenv("WQ_FAKE_GROK_MODE", "sandbox")
    sleeps = []
    backend = GrokCLIBackend(GrokCLIConfig(binary=str(binary), sandbox="strict", max_retries=1), sleep=sleeps.append)
    assert json.loads(backend.chat([{"role": "user", "content": "one"}]))["ok"] is True
    assert json.loads(backend.chat([{"role": "user", "content": "two"}]))["ok"] is True
    argvs = [r["argv"] for r in _read_log(log)]
    assert "--sandbox" in argvs[0]
    assert all("--sandbox" not in argv for argv in argvs[1:])
    assert len(argvs) == 3 and sleeps == []
    _assert_isolated(_read_log(log))

    monkeypatch.setenv("WQ_FAKE_GROK_MODE", "fail")
    failing = GrokCLIBackend(GrokCLIConfig(binary=str(binary), max_retries=0))
    with pytest.raises(LLMError) as raised:
        failing.chat([{"role": "user", "content": "x"}])
    assert "grok CLI failed with exit 1: runtime error" in str(raised.value)


def test_per_call_effort_overrides_config(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    binary = install_fake_grok(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("WQ_FAKE_GROK_LOG", str(log))
    backend = GrokCLIBackend(GrokCLIConfig(binary=str(binary), effort="xhigh", max_retries=0))
    backend.chat([{"role": "user", "content": "a"}], effort="medium")
    backend.chat([{"role": "user", "content": "b"}])
    first, second = [r["argv"] for r in _read_log(log)]
    assert first[first.index("--effort") + 1] == "medium"
    assert second[second.index("--effort") + 1] == "xhigh"
