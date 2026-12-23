"""v10: threshold-proximity statistic, targeted attacker, evidence pooling."""
import dataclasses

import numpy as np
import pandas as pd

from kags_drift.evidence import pool, wilson
from kags_drift.hugging import ThresholdProximity, fuse, score_threshold
from kags_drift.simulate import DOMAINS, make_benchmark


def _score_table(n=60, T=240, seed=0):
    """Genuine entities: noisy score around 1 that rarely nears tau=3. Hugger: sits flat just under tau for 60 days."""
    rng = np.random.default_rng(seed)
    rows = []
    for cid in range(n):
        t = np.arange(T, dtype=float)
        s = 1.0 + 0.25 * rng.normal(size=T)
        if cid >= n - 6:                                     # huggers
            s[100:160] = 2.6 + 0.05 * rng.normal(size=60)
        rows.append(pd.DataFrame(dict(client_id=cid, t=t, s=s)))
    d = pd.concat(rows, ignore_index=True)
    return d, n


def test_statistic_catches_a_hugger_when_the_premise_holds():
    d, n = _score_table()
    feats = d[["client_id", "t"]]
    gen = list(range(n - 6))
    tp = ThresholdProximity().fit(feats, d.s.to_numpy(), gen, tau=3.0)
    ev = tp.transform(feats, d.s.to_numpy())["tpd_evidence"]
    mx = ev.groupby(d.client_id).max()
    assert mx.iloc[-6:].min() > mx.iloc[:-6].max()           # every hugger beats every genuine entity


def test_statistic_is_causal():
    d, n = _score_table(n=20)
    feats = d[["client_id", "t"]]
    tp = ThresholdProximity().fit(feats, d.s.to_numpy(), list(range(14)), tau=3.0)
    full = tp.transform(feats, d.s.to_numpy())
    m = (d.client_id == 18) & (d.t < 130)
    part = tp.transform(feats[m], d.s.to_numpy()[m.to_numpy()])
    assert np.allclose(part.to_numpy(), full[m].to_numpy())


def test_fuse_and_threshold_helpers():
    d, n = _score_table(n=30)
    feats = d[["client_id", "t"]]
    q = score_threshold(feats, d.s, list(range(20)), 0.05)
    assert q > 1.0
    f = fuse(d.s, d.s * 0, feats, list(range(20)), 0.05)
    assert len(f) == len(d) and np.isfinite(f).all()


def test_targeted_attacker_copies_spread_and_timing():
    dom = dataclasses.replace(DOMAINS["synth"], target_stat=True)
    s, c = make_benchmark(120, 3, domain=dom)
    sd, cv = {}, {}
    for ep in ("benign", "synthetic_cultivation"):
        v, k = [], []
        for i in c[c.episode == ep].client_id[:20]:
            g = s[(s.client_id == i) & (s.t > 60) & (s.t < 120)]
            v.append(g[list(dom.dims)].std().mean())
            k.append(np.std(np.diff(g.t)) / np.mean(np.diff(g.t)))
        sd[ep], cv[ep] = np.mean(v), np.mean(k)
    assert abs(sd["synthetic_cultivation"] - sd["benign"]) < 0.25 * sd["benign"]
    assert abs(cv["synthetic_cultivation"] - cv["benign"]) < 0.25 * cv["benign"]


def test_wilson_and_pooling():
    lo, hi = wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    rows = [dict(setting="a", seed=s, detector="d", attackers=10, caught=6, days_before_bust_out=5.0, genuine=20,
                 false_alarms=1, thin_file=0, thin_file_false_alarms=np.nan) for s in (1, 2, 3)]
    t = pool(rows)
    assert t.caught.iloc[0] == "18/30" and abs(t.detection.iloc[0] - 0.6) < 1e-9
