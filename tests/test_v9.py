"""v9: new-account simulator, cohort maturation model, late-label start dating."""
import dataclasses

import numpy as np

from kags_drift.features import build_features, cohort_baseline
from kags_drift.maturation import MAT, MaturationModel, infer_cultivation_start
from kags_drift.simulate import ATTACKS, DOMAINS, make_benchmark


def _small(mimic=0.0):
    dom = dataclasses.replace(DOMAINS["synth"], mimic=mimic)
    s, c = make_benchmark(150, 3, domain=dom)
    base = cohort_baseline(s, c, dom.dims, [], until_day=20.0)
    f = build_features(s, dims=dom.dims, action_idx=dom.action_idx, base_days=dom.base_days, baseline=base, signal_cols=[])
    return dom, s, c, f


def test_synthetic_attacker_is_cleaner_and_more_regular_than_genuine():
    dom, s, c, _ = _small()
    assert "synthetic_cultivation" in ATTACKS
    sd, cv = {}, {}
    for ep in ("benign", "synthetic_cultivation"):
        v, k = [], []
        for i in c[c.episode == ep].client_id[:25]:
            g = s[(s.client_id == i) & (s.t > 60) & (s.t < 120)]
            v.append(g[list(dom.dims)].std().mean())
            k.append(np.std(np.diff(g.t)) / np.mean(np.diff(g.t)))
        sd[ep], cv[ep] = np.mean(v), np.mean(k)
    assert sd["synthetic_cultivation"] < 0.7 * sd["benign"] and cv["synthetic_cultivation"] < 0.5 * cv["benign"]
    a = c[c.is_attack]
    assert (a.onset < a.bust_start).all() and (a.bust_start < a.cashout).all()


def test_maturation_features_finite_causal_and_separate():
    dom, s, c, f = _small()
    tr = c.loc[(c.split == "train") & (c.episode == "benign"), "client_id"]
    mm = MaturationModel(dom.dims).fit(f, tr)
    full = mm.features(f)
    assert np.isfinite(full[MAT].to_numpy()).all()
    cid = f.client_id.iloc[len(f) // 2]
    cut = f[f.client_id == cid].iloc[: 60]                     # the first 60 sessions must not change
    assert np.allclose(mm.features(cut)[MAT].to_numpy(), full.loc[cut.index, MAT].to_numpy())
    ep = f.client_id.map(c.set_index("client_id").episode)
    late = (f.t > 60) & (f.t < 120)
    r = full.mat_rare_all
    assert r[late & (ep == "synthetic_cultivation")].mean() > 2 * r[late & (ep == "benign")].mean()


def test_variance_changepoint_dates_the_start():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 200, 600))
    x = np.where(t < 50, 1.0, 0.25) * rng.chisquare(1, 600)
    est = infer_cultivation_start(t, x, 200.0)
    assert abs(est - 50) < 8
