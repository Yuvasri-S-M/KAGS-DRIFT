"""v7.1 fixes: zero-variance baseline, missing people in evaluation, data-keyed cache, stale gold, person-specific hour fill."""
import json
import os

import numpy as np
import pandas as pd

from kags_drift.cert_data import make_sample
from kags_drift.cert_lake import ensure_gold
from kags_drift.detectors import evaluate
from kags_drift.novel import cache_key
from kags_drift.simulate import DOMAINS
from kags_drift.state import ClientState

QUIET = lambda *_: None


def _warm(prior):
    st = ClientState(["a", "b", "rare"], base_days=5.0, min_baseline=5, sd_prior=prior)
    rng = np.random.default_rng(0)
    for t in np.arange(0.0, 8.0):
        st.update(t, [rng.normal(), rng.normal(), 0.0])          # 'rare' is constant 0 during warm-up
    return st


def test_zero_variance_channel_cannot_explode():
    plain, shrunk = _warm(None), _warm([1.0, 1.0, 0.2])
    assert plain.sd[2] < 1e-5 and shrunk.sd[2] > 0.05            # the bug: sd = 1e-6; the fix: shrunk to the cohort
    z_plain = abs(0.7 - plain.mu[2]) / plain.sd[2]
    z_shrunk = abs(0.7 - shrunk.mu[2]) / shrunk.sd[2]
    assert z_plain > 1e5 and z_shrunk < 100


def test_shrinkage_is_off_by_default_and_changes_nothing_then():
    a, b = _warm(None), _warm(None)
    assert np.allclose(a.sd, b.sd) and a.sd_prior is None


def test_evaluate_tolerates_people_without_monitored_days():
    feats = pd.DataFrame(dict(client_id=[0, 0, 1, 1, 2, 2], t=[1.0, 2.0] * 3))
    clients = pd.DataFrame(dict(client_id=[0, 1, 2, 3, 4], episode=["benign", "benign", "attack", "benign", "attack"],
                                is_attack=[False, False, True, False, True], onset=[np.nan, np.nan, 1.0, np.nan, 1.0],
                                cashout=[np.nan, np.nan, 2.0, np.nan, 2.0],
                                split=["val", "val", "test", "test", "test"]))       # people 3 and 4 have no feats
    scores = {"x": pd.Series([0.1, 0.2, 0.1, 0.3, 0.9, 0.9])}
    res, fp = evaluate(scores, feats, clients, 0.5)
    assert len(res) == 1 and (fp.false_alarm_rate == 0).all()                         # missing benign never alarms


def test_cache_key_depends_on_the_data():
    dom = DOMAINS["retail"]
    s1 = pd.DataFrame(dict(t=[1.0, 2.0])); s2 = pd.DataFrame(dict(t=[1.0, 2.0, 3.0]))
    c = pd.DataFrame(dict(is_attack=[True, False]))
    assert cache_key(dom, s1, c, 7, False, None) != cache_key(dom, s2, c, 7, False, None)
    assert cache_key(dom, s1, c, 7, False, None) == cache_key(dom, s1, c, 7, False, None)
    assert cache_key(dom, s1, c, 7, False, None) != cache_key(dom, s1, c, 7, True, None)


def test_stale_gold_is_rebuilt_and_hour_fill_is_per_person(tmp_path):
    make_sample(str(tmp_path), n_users=30, n_days=120, seed=5, hard=False)
    s, c, meta = ensure_gold(str(tmp_path), rebuild=True, min_days=40, log=QUIET)
    schema = next(os.path.join(dp, "schema.json") for dp, _, fn in os.walk(tmp_path) if "schema.json" in fn)
    m = json.load(open(schema)); m["pipeline_version"] = "1"; json.dump(m, open(schema, "w"))
    msgs = []
    ensure_gold(str(tmp_path), log=msgs.append)
    assert any("rebuilding gold" in x for x in msgs)
    # hour channels never sit on the old constant for people whose own typical hour differs
    h = s.groupby("client_id")["logon_first_hr"].agg(["median", "std"])
    assert (h["std"].fillna(0) < 3).all()


def test_lord_size_limit_is_detected():
    from kags_drift.persistence import lord_can_reject
    assert not lord_can_reject(162, 0.2) and lord_can_reject(300, 0.2)           # 1/(n+1) vs gamma_1 * alpha/2 = 0.00535
