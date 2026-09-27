import json

import pytest

from generation_two.brain_miner.brain_api import (
    BrainAuthError,
    BrainClient,
    BrainError,
    ConcurrencyLimitError,
)
from generation_two.brain_miner.config import SimSettings, load_brain_login, simulation_payload


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.content = b"" if body is None else json.dumps(body).encode()
        self.text = self.content.decode()

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def _next(self, method, url):
        for (m, suffix), queue in self.routes.items():
            if m == method and url.endswith(suffix) and queue:
                return queue.pop(0)
        raise AssertionError(f"unexpected {method} {url}")

    def post(self, url, auth=None, timeout=None):
        self.calls.append(("POST", url, None, None))
        return self._next("POST", url)

    def request(self, method, url, params=None, json=None, timeout=None):
        self.calls.append((method, url, params, json))
        return self._next(method, url)


AUTH_OK = FakeResponse(201, {"user": {"id": "U1"}, "token": {"expiry": 14400.0}, "permissions": ["CONSULTANT", "MULTI_SIMULATION"]})


def make_client(routes, now=None):
    clock = {"t": 1000.0}
    sleeps = []
    session = FakeSession({("POST", "/authentication"): [AUTH_OK], **routes})
    client = BrainClient(
        "user@example.com",
        "pw",
        session=session,
        sleep=lambda s: sleeps.append(s) or clock.__setitem__("t", clock["t"] + s),
        clock=lambda: clock["t"],
    )
    return client, session, sleeps


def test_authenticate_records_permissions_and_expiry():
    client, session, _ = make_client({})
    info = client.authenticate()
    assert info["user_id"] == "U1"
    assert "MULTI_SIMULATION" in client.permissions
    assert "user@example.com" not in repr(client)


def test_persona_challenge_raises_auth_error():
    session = FakeSession({("POST", "/authentication"): [FakeResponse(401, {}, {"WWW-Authenticate": "persona"})]})
    client = BrainClient("a", "b", session=session)
    with pytest.raises(BrainAuthError, match="biometric"):
        client.authenticate()


def test_request_retries_429_and_5xx_then_succeeds():
    client, session, sleeps = make_client(
        {("GET", "/users/self"): [FakeResponse(429, {}, {"Retry-After": "3"}), FakeResponse(503, {}), FakeResponse(200, {"id": "U1"})]}
    )
    assert client.get_json("/users/self") == {"id": "U1"}
    assert sleeps[0] == 3.0
    assert len(sleeps) == 2


def test_request_reauthenticates_once_on_401():
    client, session, _ = make_client({("GET", "/users/self"): [FakeResponse(401, {}), FakeResponse(200, {"id": "U1"})]})
    session.routes[("POST", "/authentication")].append(AUTH_OK)
    assert client.get_json("/users/self")["id"] == "U1"
    assert sum(1 for c in session.calls if c[1].endswith("/authentication")) == 2


def test_poll_follows_retry_after():
    client, _, sleeps = make_client(
        {("GET", "/simulations/abc"): [FakeResponse(200, None, {"Retry-After": "2.5"}), FakeResponse(200, {"status": "COMPLETE", "alpha": "A1"})]}
    )
    data = client.poll("https://api.worldquantbrain.com/simulations/abc")
    assert data["alpha"] == "A1"
    assert sleeps == [2.5]


def test_start_simulations_single_and_multi_bodies():
    loc = {"Location": "https://api.worldquantbrain.com/simulations/p1"}
    client, session, _ = make_client({("POST", "/simulations"): [FakeResponse(201, None, loc), FakeResponse(201, None, loc)]})
    payload = simulation_payload("rank(close)", SimSettings().as_dict())
    assert client.start_simulations([payload]).endswith("/p1")
    assert isinstance(session.calls[-1][3], dict)
    client.start_simulations([payload, payload])
    assert isinstance(session.calls[-1][3], list)
    with pytest.raises(ValueError):
        client.start_simulations([payload] * 11)


def test_start_simulations_concurrency_limit_is_not_retried():
    client, _, _ = make_client({("POST", "/simulations"): [FakeResponse(429, {"detail": "CONCURRENT_SIMULATION_LIMIT_EXCEEDED"})]})
    with pytest.raises(ConcurrencyLimitError):
        client.start_simulations([simulation_payload("rank(close)", SimSettings().as_dict())])


def test_wait_simulation_resolves_children():
    client, _, _ = make_client(
        {
            ("GET", "/simulations/parent"): [FakeResponse(200, {"children": ["c1", "c2"], "status": "COMPLETE"})],
            ("GET", "/simulations/c1"): [FakeResponse(200, {"status": "COMPLETE", "alpha": "A1", "regular": "rank(close)"})],
            ("GET", "/simulations/c2"): [FakeResponse(200, {"status": "ERROR", "message": "unknown variable"})],
        }
    )
    outcomes = client.wait_simulation("https://api.worldquantbrain.com/simulations/parent")
    assert [o.status for o in outcomes] == ["COMPLETE", "ERROR"]
    assert outcomes[0].ok and outcomes[0].expr == "rank(close)"
    assert not outcomes[1].ok and "unknown" in outcomes[1].message


def test_paginate_uses_offset_and_count():
    page1 = FakeResponse(200, {"count": 3, "results": [{"id": "a"}, {"id": "b"}]})
    page2 = FakeResponse(200, {"count": 3, "results": [{"id": "c"}]})
    client, session, _ = make_client({("GET", "/data-fields"): [page1, page2]})
    rows = client.data_fields("USA", 1, "TOP3000", dataset_id="pv1")
    assert [r["id"] for r in rows] == ["a", "b", "c"]
    offsets = [c[2]["offset"] for c in session.calls if c[1].endswith("/data-fields")]
    assert offsets == [0, 2]


def test_yearly_stats_maps_schema():
    body = {"schema": {"properties": [{"name": "year"}, {"name": "sharpe"}]}, "records": [["2022", 1.5], ["2023", 2.0]]}
    client, _, _ = make_client({("GET", "/alphas/A1/recordsets/yearly-stats"): [FakeResponse(200, body)]})
    assert client.yearly_stats("A1") == [{"year": "2022", "sharpe": 1.5}, {"year": "2023", "sharpe": 2.0}]


def test_get_json_raises_on_client_error():
    client, _, _ = make_client({("GET", "/alphas/X"): [FakeResponse(404, {"detail": "not found"})]})
    with pytest.raises(BrainError):
        client.get_alpha("X")


def test_load_brain_login_prefers_env(monkeypatch, tmp_path):
    secret = tmp_path / "login.json"
    secret.write_text(json.dumps(["file@example.com", "filepw"]))
    monkeypatch.delenv("WQ_BRAIN_EMAIL", raising=False)
    monkeypatch.delenv("WQ_BRAIN_PASSWORD", raising=False)
    monkeypatch.setenv("WQ_BRAIN_SECRET_FILE", str(secret))
    assert load_brain_login() == ("file@example.com", "filepw")
    monkeypatch.setenv("WQ_BRAIN_EMAIL", "env@example.com")
    monkeypatch.setenv("WQ_BRAIN_PASSWORD", "envpw")
    assert load_brain_login() == ("env@example.com", "envpw")


def test_sim_settings_payload_defaults():
    payload = simulation_payload("rank(close)", SimSettings().with_overrides(decay=4, bogus=1).as_dict())
    assert payload["type"] == "REGULAR"
    assert payload["settings"]["instrumentType"] == "EQUITY"
    assert payload["settings"]["decay"] == 4
    assert "bogus" not in payload["settings"]


def test_check_alpha_repolls_pending_correlations():
    pending = {"is": {"checks": [{"name": "PROD_CORRELATION", "result": "PENDING"}, {"name": "LOW_SHARPE", "result": "PASS"}]}}
    done = {"is": {"checks": [{"name": "PROD_CORRELATION", "result": "PASS", "value": 0.41}, {"name": "LOW_SHARPE", "result": "PASS"}]}}
    client, _, sleeps = make_client({("GET", "/alphas/A1/check"): [FakeResponse(200, pending), FakeResponse(200, done)]})
    checks = client.check_alpha("A1", pending_wait=7.0)
    assert checks[0]["value"] == 0.41
    assert sleeps == [7.0]


def test_warning_status_with_alpha_counts_as_success_and_limit_is_parsed():
    from generation_two.brain_miner.brain_api import daily_limit_remaining

    message = "You are 884 simulations away from breaching the daily simulation limit. If you exceed this limit..."
    outcome = BrainClient._outcome({"status": "WARNING", "alpha": "A1", "message": message, "regular": "rank(close)"})
    assert outcome.ok and outcome.alpha_id == "A1"
    assert not BrainClient._outcome({"status": "WARNING", "message": message}).ok
    assert daily_limit_remaining(message) == 884
    assert daily_limit_remaining("You are 1,204 simulations away from breaching the daily simulation limit") == 1204
    assert daily_limit_remaining("unknown variable") is None
