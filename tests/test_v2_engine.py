import pytest

from kags_drift.engine import DriftEngine
from kags_drift.experiment import build_benchmark
from kags_drift.model import train_model
from kags_drift.simulate import DIMS, DOMAINS, SIGNALS
from kags_drift.state import InvalidEventError
from test_engine import _CACHE, small_artifact

_MULE = {}


def mule_artifact():
    if "art" not in _MULE:
        s, c, _, _ = build_benchmark(240, 0.05, 12, "mule")
        _MULE["art"] = train_model(s, c, fpr=0.05, seed=12, domain="mule")
        _MULE["data"] = (s, c)
    return _MULE["art"]


def _feed_until_alert(eng, cid, g, dims, tag, with_signals=True):
    for row in g.itertuples(index=False):
        vals = {d: getattr(row, d) for d in dims}
        sig = {s: getattr(row, s) for s in SIGNALS} if with_signals else None
        r = eng.ingest(f"{tag}{cid}", row.t, vals, sig)
        if r.alert:
            return r
    return None


def test_retail_artifact_declares_v2_contract():
    art = small_artifact()
    assert art["domain"] == "retail" and art["signals"] == SIGNALS and art["baseline"] is None


def test_signals_validation_in_engine():
    eng = DriftEngine(small_artifact())
    vals = {d: 0.0 for d in DIMS}
    with pytest.raises(InvalidEventError):
        eng.ingest("a", 1.0, vals, {"bogus": 1.0})
    eng.ingest("a", 1.0, vals, {"failed_logins": 2.0})          # known signal: accepted


def test_alert_queue_and_resolution_flow():
    eng = DriftEngine(small_artifact())
    s, c = _CACHE["data"]
    ids = c[(c.split == "train") & (c.episode == "takeover_slow")].client_id.tolist()
    alerted = []
    for cid in ids:
        g = s[s.client_id == cid].sort_values("t")
        r = _feed_until_alert(eng, cid, g, DIMS, "s")
        if r is not None:
            alerted.append((f"s{cid}", r))
    assert alerted, "expected at least one takeover to alert on training clients"
    q = eng.open_alerts()
    assert q and [a["priority"] for a in q] == sorted([a["priority"] for a in q], reverse=True)
    top = q[0]
    assert top["tier"] in ("high", "critical") and top["action"]
    assert eng.resolve(top["client_id"], "fraud") is True
    assert all(a["client_id"] != top["client_id"] for a in eng.open_alerts())
    assert eng.resolve("nobody", "fraud") is False
    with pytest.raises(InvalidEventError):
        eng.resolve(top["client_id"], "maybe")


def test_genuine_resolution_reanchors_the_client():
    eng = DriftEngine(small_artifact())
    s, c = _CACHE["data"]
    cid = int(c[(c.split == "train") & (c.episode == "life_event")].client_id.iloc[0])
    g = s[s.client_id == cid].sort_values("t")
    for row in g.itertuples(index=False):
        if row.t > 90:
            break
        eng.ingest("le", row.t, {d: getattr(row, d) for d in DIMS}, {x: getattr(row, x) for x in SIGNALS})
    assert eng.resolve("le", "genuine") is True
    assert eng.client_summary("le")["reanchors"] == 1


def test_resolve_during_warmup_is_rejected():
    eng = DriftEngine(small_artifact())
    eng.ingest("w", 1.0, {d: 0.0 for d in DIMS})
    with pytest.raises(ValueError):
        eng.resolve("w", "genuine")


def test_mule_engine_scores_from_first_event_and_rejects_signals():
    art = mule_artifact()
    assert art["domain"] == "mule" and art["baseline"] is not None and art["signals"] == []
    eng = DriftEngine(art)
    dims = list(DOMAINS["mule"].dims)
    r = eng.ingest("m1", 0.1, {d: 0.0 for d in dims})
    assert r.status == "scored" and 0.0 <= r.score <= 1.0
    with pytest.raises(InvalidEventError):
        eng.ingest("m1", 0.2, {d: 0.0 for d in dims}, {"failed_logins": 1.0})
