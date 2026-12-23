import os
import tempfile
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from kags_drift.api import create_app  # noqa: E402
from kags_drift.model import save_artifact  # noqa: E402
from kags_drift.simulate import DIMS  # noqa: E402
from test_engine import small_artifact  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _client():
    path = os.path.join(tempfile.mkdtemp(), "m.joblib")
    save_artifact(path, small_artifact())
    return TestClient(create_app(path))


def _ev(cid, day, val=0.0):
    return {"client_id": cid, "timestamp": (T0 + timedelta(days=day)).isoformat(),
            "features": {d: val for d in DIMS}}


def test_health_schema_and_event_flow():
    with _client() as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/v1/schema").json()["features"] == DIMS
        r = c.post("/v1/events", json=_ev("a", 0))
        assert r.status_code == 200 and r.json()["status"] == "warming_up"
        assert c.get("/v1/clients/a").status_code == 200
        assert c.delete("/v1/clients/a").status_code == 204
        assert c.get("/v1/clients/a").status_code == 404


def test_errors_map_to_http_codes():
    with _client() as c:
        c.post("/v1/events", json=_ev("a", 5))
        assert c.post("/v1/events", json=_ev("a", 1)).status_code == 409
        bad = _ev("a", 6); bad["features"].pop(DIMS[0])
        assert c.post("/v1/events", json=bad).status_code == 422


def test_api_key_enforced_when_set(monkeypatch=None):
    os.environ["KAGS_API_KEY"] = "secret"
    try:
        with _client() as c:
            assert c.post("/v1/events", json=_ev("a", 0)).status_code == 401
            assert c.post("/v1/events", json=_ev("a", 0), headers={"X-API-Key": "secret"}).status_code == 200
            assert c.get("/health").status_code == 200
    finally:
        del os.environ["KAGS_API_KEY"]


def test_domain_param_schema_and_unknown_domain():
    with _client() as c:
        sch = c.get("/v1/schema").json()
        assert sch["domain"] == "retail" and sch["signals"] and sch["baseline"] == "own history"
        assert c.get("/v1/schema", params={"domain": "mule"}).status_code == 404   # not loaded here
        assert c.get("/health").json()["domains"] == ["retail"]


def test_signals_alerts_and_resolve_routes():
    with _client() as c:
        ev = _ev("a", 0)
        ev["signals"] = {"failed_logins": 2, "reset_requests": 0, "support_contacts": 0}
        assert c.post("/v1/events", json=ev).status_code == 200
        bad = _ev("a", 1)
        bad["signals"] = {"bogus": 1}
        assert c.post("/v1/events", json=bad).status_code == 422
        assert c.get("/v1/alerts").json() == []
        # still warming up: re-anchoring is rejected, unknown clients are 404
        assert c.post("/v1/clients/a/resolve", json={"verdict": "genuine"}).status_code == 409
        assert c.post("/v1/clients/nobody/resolve", json={"verdict": "fraud"}).status_code == 404
        assert c.post("/v1/clients/a/resolve", json={"verdict": "maybe"}).status_code == 422
