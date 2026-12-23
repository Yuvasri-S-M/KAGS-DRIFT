import pytest

from kags_drift.engine import DriftEngine
from kags_drift.experiment import build_benchmark
from kags_drift.model import load_artifact, save_artifact, train_model
from kags_drift.simulate import DIMS
from kags_drift.state import InvalidEventError, OutOfOrderError

_CACHE = {}


def legacy_artifact():
    """Signal-free retail model (the v0.1 behavior): no precursor telemetry needed at scoring time."""
    if "legacy" not in _CACHE:
        s, c, _, _ = build_benchmark(240, 0.05, 11)
        _CACHE["legacy"] = train_model(s, c, fpr=0.05, seed=11, use_signals=False)
    return _CACHE["legacy"]


def small_artifact():
    if "art" not in _CACHE:
        s, c, _, _ = build_benchmark(240, 0.05, 11)
        _CACHE["art"] = train_model(s, c, fpr=0.05, seed=11)
        _CACHE["data"] = (s, c)
    return _CACHE["art"]


def test_artifact_roundtrip(tmp_path=None):
    import os
    import tempfile
    d = tmp_path or tempfile.mkdtemp()
    p = os.path.join(str(d), "m.joblib")
    save_artifact(p, small_artifact())
    art = load_artifact(p)
    assert art["threshold"] == small_artifact()["threshold"] and art["dims"] == DIMS


def test_engine_warmup_then_scores_in_range():
    eng = DriftEngine(small_artifact())
    s, c = _CACHE["data"]
    cid = int(c[~c.is_attack].client_id.iloc[0])
    g = s[s.client_id == cid].sort_values("t")
    results = [eng.ingest("c1", t, dict(zip(DIMS, y))) for t, y in zip(g.t, g[DIMS].to_numpy())]
    assert results[0].status == "warming_up"
    scored = [r for r in results if r.status == "scored"]
    assert scored and all(0.0 <= r.score <= 1.0 for r in scored)
    assert eng.client_summary("c1")["frozen"] is True
    assert eng.forget("c1") and eng.client_summary("c1") is None


def test_engine_rejects_bad_input():
    eng = DriftEngine(small_artifact())
    eng.ingest("x", 1.0, {d: 0.0 for d in DIMS})
    with pytest.raises(OutOfOrderError):
        eng.ingest("x", 0.5, {d: 0.0 for d in DIMS})
    with pytest.raises(InvalidEventError):
        eng.ingest("x", 2.0, {DIMS[0]: 0.0})
    with pytest.raises(InvalidEventError):
        eng.ingest("x", 2.0, {**{d: 0.0 for d in DIMS}, "bogus": 1.0})


def test_engine_flags_a_slow_takeover_more_than_benign():
    eng = DriftEngine(legacy_artifact())
    s, c = _CACHE["data"]
    test = c[c.split == "test"]
    def run(ids, tag):
        alerted = 0
        for cid in ids:
            g = s[s.client_id == cid].sort_values("t")
            hit = False
            for t, y in zip(g.t, g[DIMS].to_numpy()):
                hit |= eng.ingest(f"{tag}{cid}", t, dict(zip(DIMS, y))).alert
            alerted += hit
        return alerted / max(len(ids), 1)
    slow = test[test.episode == "takeover_slow"].client_id.tolist()
    benign = test[test.episode == "benign"].client_id.tolist()
    assert run(slow, "s") > run(benign, "b")
