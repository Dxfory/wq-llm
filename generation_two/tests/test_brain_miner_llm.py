import inspect
import json

import pytest
import requests

from generation_two.brain_miner.llm import (
    DEFAULT_PLAYBOOK,
    LLMClient,
    LLMConfig,
    LLMError,
    build_field_annotation_messages,
    build_hypothesis_messages,
    build_repair_messages,
    extract_json,
    parse_field_annotations,
    parse_hypotheses,
    parse_repairs,
)

_ENV_KEYS = ("WQ_LLM_BASE_URL", "WQ_LLM_API_KEY", "WQ_LLM_MODEL", "WQ_LLM_TIMEOUT")
_UNITS = (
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


class FakeResponse:
    def __init__(self, status_code, payload=None, headers=None):
        self.status_code = status_code
        self._payload = {} if payload is None else payload
        self.headers = headers or {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if not self._responses:
            raise AssertionError("unexpected extra POST")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _config(**overrides):
    values = {
        "base_url": "https://llm.example/v1/",
        "api_key": "sk-test-DO-NOT-LEAK",
        "model": "test-model",
        "timeout": 12.5,
        "max_retries": 3,
        "temperature": 0.3,
    }
    values.update(overrides)
    return LLMConfig(**values)


def _ok(content, status=200, headers=None):
    return FakeResponse(status, {"choices": [{"message": {"content": content}}]}, headers)


def _http(status, headers=None, payload=None):
    return FakeResponse(status, {} if payload is None else payload, headers)


def _clear_env(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _blob(messages):
    return "\n".join(message["content"] for message in messages)


def _accepts_ts(template):
    if "ts_" in template:
        return True, ""
    return False, "needs ts_"


def test_config_from_env_and_repr_masks_api_key(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("WQ_LLM_BASE_URL", "  https://llm.example/v1/  ")
    monkeypatch.setenv("WQ_LLM_API_KEY", "sk-test-DO-NOT-LEAK")
    monkeypatch.setenv("WQ_LLM_MODEL", " test-model ")
    monkeypatch.setenv("WQ_LLM_TIMEOUT", "12.5")
    cfg = LLMConfig.from_env()
    assert cfg.base_url == "https://llm.example/v1/"
    assert cfg.api_key == "sk-test-DO-NOT-LEAK"
    assert cfg.model == "test-model"
    assert cfg.timeout == 12.5
    assert cfg.max_retries == 3
    assert cfg.temperature == 0.3
    rendered = repr(cfg)
    assert "sk-test-DO-NOT-LEAK" not in rendered
    assert "api_key='***'" in rendered
    assert "https://llm.example/v1/" in rendered


def test_from_env_missing_or_invalid_uses_defaults(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("WQ_LLM_API_KEY", "   ")
    monkeypatch.setenv("WQ_LLM_TIMEOUT", "nope")
    cfg = LLMConfig.from_env()
    assert cfg.base_url is None
    assert cfg.api_key is None
    assert cfg.model is None
    assert cfg.timeout == 60.0
    assert "api_key=None" in repr(cfg)
    assert not LLMClient(cfg, session=FakeSession([])).is_configured()


def test_is_configured_requires_base_url_key_and_model():
    assert LLMClient(_config()).is_configured()
    assert not LLMClient(_config(api_key="")).is_configured()
    assert not LLMClient(_config(api_key="   ")).is_configured()
    assert not LLMClient(_config(model=None)).is_configured()
    assert not LLMClient(_config(base_url=None)).is_configured()
    assert issubclass(LLMError, RuntimeError)


def test_chat_request_shape_and_json_mode():
    session = FakeSession([_ok('{"ok": true}')])
    sleeps = []
    client = LLMClient(_config(), session, sleeps.append)
    messages = [{"role": "user", "content": "annotate"}]
    assert client.chat(messages, max_tokens=321) == '{"ok": true}'
    call = session.calls[0]
    assert call["url"] == "https://llm.example/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-test-DO-NOT-LEAK"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["timeout"] == 12.5
    assert call["json"]["model"] == "test-model"
    assert call["json"]["messages"] == messages
    assert call["json"]["temperature"] == 0.3
    assert call["json"]["max_tokens"] == 321
    assert call["json"]["response_format"] == {"type": "json_object"}
    assert sleeps == []

    session = FakeSession([_ok("plain")])
    client = LLMClient(_config(), session, sleeps.append)
    assert client.chat(messages, temperature=0.0, json_mode=False) == "plain"
    body = session.calls[0]["json"]
    assert body["temperature"] == 0.0
    assert "response_format" not in body


def test_chat_retries_429_with_retry_after_then_exponential():
    session = FakeSession(
        [
            _http(429, headers={"Retry-After": "7"}),
            _http(500, headers={"retry-after": "soon"}),
            _ok("recovered"),
        ]
    )
    sleeps = []
    client = LLMClient(_config(max_retries=3), session, sleeps.append)
    assert client.chat([{"role": "user", "content": "hi"}]) == "recovered"
    assert sleeps == [7.0, 2.0]
    assert len(session.calls) == 3


def test_chat_failure_after_retries_raises_without_leaking_key():
    session = FakeSession([_http(503), _http(500), _http(502)])
    sleeps = []
    client = LLMClient(_config(max_retries=2), session, sleeps.append)
    with pytest.raises(LLMError) as raised:
        client.chat([{"role": "user", "content": "hi"}])
    assert len(session.calls) == 3
    assert sleeps == [1.0, 2.0]
    assert "sk-test-DO-NOT-LEAK" not in str(raised.value)
    assert "502" in str(raised.value)


def test_chat_does_not_retry_client_errors_or_malformed_success():
    session = FakeSession([_http(400, payload={"error": "bad"}), _ok("later")])
    sleeps = []
    client = LLMClient(_config(max_retries=3), session, sleeps.append)
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(session.calls) == 1
    assert sleeps == []

    session = FakeSession([FakeResponse(200, {"choices": []}), _ok("later")])
    client = LLMClient(_config(max_retries=3), session, sleeps.append)
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(session.calls) == 1


def test_chat_unconfigured_does_not_call_session():
    session = FakeSession([_ok("nope")])
    client = LLMClient(LLMConfig(None, None, None), session, lambda _seconds: None)
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])
    assert session.calls == []


def test_transport_error_redacts_api_key_and_retries():
    secret = "sk-test-DO-NOT-LEAK"

    class LeakySession:
        def __init__(self):
            self.calls = 0

        def post(self, url, headers=None, json=None, timeout=None):
            self.calls += 1
            if self.calls == 1:
                leaked = headers["Authorization"].split(" ", 1)[1]
                raise requests.ConnectionError(f"boom {leaked}")
            return _ok("ok")

    session = LeakySession()
    sleeps = []
    client = LLMClient(_config(max_retries=1, api_key=secret), session, sleeps.append)
    assert client.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert sleeps == [1.0]
    assert session.calls == 2

    session = LeakySession()
    client = LLMClient(_config(max_retries=0, api_key=secret), session, sleeps.append)
    with pytest.raises(LLMError) as raised:
        client.chat([{"role": "user", "content": "hi"}])
    assert secret not in str(raised.value)
    assert raised.value.__cause__ is None


def test_extract_json_fences_prose_and_first_value():
    assert extract_json('```json\n{"a": 1, "b": [2]}\n```') == {"a": 1, "b": [2]}
    assert extract_json('notes before [1, {"k": 2}] trailing') == [1, {"k": 2}]
    assert extract_json('see {oops} then {"ok": true}') == {"ok": True}
    assert extract_json('prefix {"a": 1} {"b": 2}') == {"a": 1}
    assert extract_json(json.dumps(json.dumps({"a": 1}))) == {"a": 1}
    with pytest.raises(LLMError):
        extract_json("no structured data here")
    with pytest.raises(LLMError):
        extract_json("42")
    with pytest.raises(LLMError):
        extract_json("null")


def test_parse_field_annotations_drops_unknown_and_coerces_enums():
    concept = "c" * 250
    notes = "n" * 210
    payload = {
        "fields": [
            {
                "id": "sales",
                "concept": concept,
                "unit": "Currency_Amount",
                "update_frequency": "Quarterly",
                "signal_candidate": "true",
                "normalizer": "CAP",
                "direction": "Positive",
                "notes": notes,
            },
            {"id": "not_in_catalog", "unit": "price", "signal_candidate": True},
            {
                "id": "sales",
                "concept": "second",
                "unit": "price",
                "signal_candidate": False,
            },
            {
                "id": "fy_end",
                "concept": "fiscal year",
                "unit": "BANANA",
                "update_frequency": "hourly",
                "normalizer": "employees",
                "direction": "up",
                "signal_candidate": 0,
                "notes": None,
            },
            {"id": "flag", "signal_candidate": "false", "unit": "score"},
        ]
    }
    text = "annotation follows\n```json\n" + json.dumps(payload) + "\n```\nthanks"
    parsed = parse_field_annotations(text, {"sales", "fy_end", "flag"})
    assert list(parsed) == ["sales", "fy_end", "flag"]
    assert "not_in_catalog" not in parsed
    sales = parsed["sales"]
    assert sales["concept"] == "c" * 200
    assert sales["notes"] == "n" * 200
    assert sales["unit"] == "currency_amount"
    assert sales["update_frequency"] == "quarterly"
    assert sales["normalizer"] == "cap"
    assert sales["direction"] == "positive"
    assert sales["signal_candidate"] is True
    fiscal = parsed["fy_end"]
    assert fiscal["unit"] == "other"
    assert fiscal["update_frequency"] == "unknown"
    assert fiscal["normalizer"] == "none"
    assert fiscal["direction"] == "unknown"
    assert fiscal["signal_candidate"] is False
    assert fiscal["notes"] == ""
    assert parsed["flag"]["signal_candidate"] is False
    with pytest.raises(LLMError):
        parse_field_annotations("not json", {"sales"})


def test_field_annotation_prompt_lists_units_and_carries_fields():
    messages = build_field_annotation_messages(
        {"id": "fundamental6", "name": "Fundamentals", "description": "reported items", "category": "fundamental"},
        [
            {"id": "sales", "description": "net sales", "type": "MATRIX", "coverage": 0.9, "extra": "drop-me"},
            "not-a-field",
        ],
    )
    assert [message["role"] for message in messages] == ["system", "user"]
    blob = _blob(messages)
    for unit in _UNITS:
        assert unit in blob
    assert "update_frequency" in blob
    assert "fiscal-period" in blob
    assert "comparable across stocks" in blob
    assert "expected sign of future returns" in blob
    assert "fundamental6" in blob
    assert "sales" in blob
    assert "drop-me" not in blob


def test_parse_hypotheses_validates_settings_and_dedupes():
    calls = []

    def validate(template):
        calls.append(template)
        return _accepts_ts(template)

    payload = {
        "hypotheses": [
            {
                "name": " Earnings drift ",
                "rationale": " revisions lead price ",
                "template": " ts_rank(X, 60) ",
                "slots": {"X": {"units": ["score", "nope"], "types": ["matrix", "MATRIX", "ROW"]}, "x": {"units": ["price"]}},
                "expected_sign": "POSITIVE",
                "settings": {
                    "neutralization": "sector",
                    "decay": 0,
                    "truncation": 0.2,
                    "pasteurization": "ON",
                },
            },
            {
                "name": "bad sign",
                "template": "ts_zscore(Y, 120)",
                "expected_sign": "sideways",
                "settings": {
                    "neutralization": "COUNTRY",
                    "decay": 21,
                    "truncation": 0.009,
                },
            },
            {
                "name": "bounds",
                "template": "ts_mean(X, 66)",
                "settings": {
                    "neutralization": "slow_and_fast",
                    "decay": "20",
                    "truncation": "0.01",
                },
            },
            {
                "name": "bool settings",
                "template": "ts_decay_linear(X, 10)",
                "settings": {"decay": True, "truncation": False, "neutralization": "FAST"},
            },
            {
                "name": "rejected",
                "template": "rank(X)",
                "expected_sign": "negative",
                "settings": {"decay": 4, "neutralization": "NOPE"},
            },
            {"name": "dup invalid", "template": "rank(X)"},
            {"name": "dup valid", "template": "ts_rank(X, 60)"},
            "not-a-dict",
            {"name": "blank", "template": "  "},
        ]
    }
    accepted, rejected = parse_hypotheses(json.dumps(payload), validate)
    assert [item["template"] for item in accepted] == [
        "ts_rank(X, 60)",
        "ts_zscore(Y, 120)",
        "ts_mean(X, 66)",
        "ts_decay_linear(X, 10)",
    ]
    first = accepted[0]
    assert first["name"] == "Earnings drift"
    assert first["rationale"] == "revisions lead price"
    assert first["expected_sign"] == "positive"
    assert first["slots"] == {"X": {"units": ["score"], "types": ["MATRIX"]}}
    assert first["settings"] == {"neutralization": "SECTOR", "decay": 0, "truncation": 0.2}
    assert "pasteurization" not in first["settings"]
    assert accepted[1]["expected_sign"] == "unknown"
    assert accepted[1]["settings"] == {}
    assert accepted[2]["settings"] == {
        "neutralization": "SLOW_AND_FAST",
        "decay": 20,
        "truncation": 0.01,
    }
    assert isinstance(accepted[2]["settings"]["decay"], int)
    assert accepted[3]["settings"] == {"neutralization": "FAST"}
    reasons = [item["reason"] for item in rejected]
    assert reasons == [
        "needs ts_",
        "duplicate template",
        "duplicate template",
        "malformed hypothesis",
        "missing template",
    ]
    assert rejected[0]["template"] == "rank(X)"
    assert rejected[0]["settings"] == {"decay": 4}
    assert calls == [
        "ts_rank(X, 60)",
        "ts_zscore(Y, 120)",
        "ts_mean(X, 66)",
        "ts_decay_linear(X, 10)",
        "rank(X)",
    ]
    limited, _rest = parse_hypotheses(json.dumps(payload), validate, max_items=1)
    assert [item["template"] for item in limited] == ["ts_rank(X, 60)"]


def test_hypothesis_prompt_states_constraints_and_context():
    messages = build_hypothesis_messages(
        {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "dataset": {"id": "fundamental6"},
            "fields": [{"id": "sales", "unit": "currency_amount"}],
            "leaderboard": [{"expr": "rank(close)", "sharpe": 1.2, "fitness": 0.8, "turnover": 0.2}],
            "failures": ["HIGH_TURNOVER on price rank"],
            "operators": ["ts_rank", "rank", "winsorize"],
            "rules": "RULE_SENTINEL",
        }
    )
    blob = _blob(messages)
    assert "60-252" in blob
    assert "ts_backfill" in blob
    assert "winsorize" in blob
    assert "2-6 operators" in blob
    assert "X1" in blob
    assert "replaced by concrete field ids" in blob
    assert "RULE_SENTINEL" in blob
    assert "ts_rank" in blob
    assert "REVERSION_AND_MOMENTUM" in blob
    assert "HIGH_TURNOVER on price rank" in blob


def test_parse_repairs_sanitizes_settings_and_dedupes():
    calls = []

    def validate(expr):
        calls.append(expr)
        return _accepts_ts(expr)

    payload = {
        "repairs": [
            {
                "expr": " ts_rank(close, 20) ",
                "settings": {"decay": 100, "truncation": 0.08, "neutralization": "market", "universe": "TOP3000"},
                "reason": " smooth turnover ",
            },
            {
                "expr": "ts_rank(close, 20)",
                "settings": {"decay": 8},
                "reason": "again",
            },
            {
                "expr": "rank(close)",
                "settings": {"decay": 4, "neutralization": "NOPE", "truncation": 0.5},
                "reason": "model reason",
            },
            {"expr": "   "},
            "nope",
            {"expr": "ts_mean(close, 5)", "reason": "shorter"},
        ]
    }
    accepted, rejected = parse_repairs(json.dumps(payload), validate, max_items=10)
    assert accepted == [
        {
            "expr": "ts_rank(close, 20)",
            "settings": {"truncation": 0.08, "neutralization": "MARKET"},
            "reason": "smooth turnover",
        },
        {"expr": "ts_mean(close, 5)", "settings": {}, "reason": "shorter"},
    ]
    assert [item["reason"] for item in rejected] == [
        "duplicate expr",
        "needs ts_",
        "missing expr",
        "malformed repair",
    ]
    assert rejected[1]["settings"] == {"decay": 4}
    assert calls == ["ts_rank(close, 20)", "rank(close)", "ts_mean(close, 5)"]
    capped, _rest = parse_repairs(json.dumps(payload), validate, max_items=1)
    assert [item["expr"] for item in capped] == ["ts_rank(close, 20)"]


def test_repair_prompt_includes_playbook_and_experiment():
    experiment = {
        "expr": "rank(sales)",
        "settings": {"neutralization": "SUBINDUSTRY", "decay": 6},
        "stats": {"sharpe": 1.1, "fitness": 0.6, "turnover": 0.8, "returns": 0.05, "drawdown": 0.1, "margin": 0.002},
        "failing_checks": [{"name": "LOW_SUB_UNIVERSE_SHARPE", "value": 0.2, "limit": 0.5}],
        "yearly": [{"year": 2022, "sharpe": -0.4, "returns": -0.02}],
    }
    messages = build_repair_messages(experiment)
    blob = _blob(messages)
    assert DEFAULT_PLAYBOOK in blob
    assert "at most 5 repairs" in blob
    assert "LOW_SUB_UNIVERSE_SHARPE" in blob
    assert "2022" in blob
    assert 'bucket(group_rank(cap, sector), range="0.1,1,0.1")' in blob
    assert "2-8 operators" in blob
    assert "no lookahead" in blob
    custom = build_repair_messages(experiment, playbook="UNIQUE_PLAYBOOK_SENTINEL")
    custom_blob = _blob(custom)
    assert "UNIQUE_PLAYBOOK_SENTINEL" in custom_blob
    assert DEFAULT_PLAYBOOK not in custom_blob


def test_public_signatures():
    chat = inspect.signature(LLMClient.chat)
    assert list(chat.parameters) == ["self", "messages", "temperature", "max_tokens", "json_mode"]
    assert chat.parameters["temperature"].default is None
    assert chat.parameters["max_tokens"].default == 2000
    assert chat.parameters["json_mode"].default is True
    init = inspect.signature(LLMClient.__init__)
    assert list(init.parameters) == ["self", "config", "session", "sleep"]
    config = inspect.signature(LLMConfig)
    assert config.parameters["timeout"].default == 60.0
    assert config.parameters["max_retries"].default == 3
    assert config.parameters["temperature"].default == 0.3
    assert list(inspect.signature(parse_hypotheses).parameters) == [
        "text",
        "validate_template",
        "max_items",
    ]
    assert list(inspect.signature(parse_repairs).parameters) == ["text", "validate_expr", "max_items"]
