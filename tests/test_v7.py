"""v7 ideas: Hawkes precursors, benign-drift atlas, persistence + conformal p-values + online FDR, onset inference."""
import numpy as np
import pandas as pd

from kags_drift.atlas import ATLAS, BenignAtlas
from kags_drift.features import build_features
from kags_drift.hawkes import BETAS, NBRS, fit_hawkes
from kags_drift.onset import changepoint, infer_onset
from kags_drift.persistence import LORDpp, benjamini_hochberg, conformal_p, lord_stream, persist_series
from kags_drift.simulate import DOMAINS, SIGNALS, make_benchmark


def test_hawkes_features_are_opt_in_and_fit_is_on_the_grid():
    s, c = make_benchmark(60, seed=3, domain="retail")
    dom, sig = DOMAINS["retail"], [x for x in SIGNALS if x in s.columns]
    plain = build_features(s, dims=dom.dims, action_idx=dom.action_idx, signal_cols=sig)
    assert not any(col.startswith("hk_") for col in plain.columns)               # default output unchanged
    hk = fit_hawkes(s, c, sig, max_entities=25)
    assert hk["beta"] in BETAS and hk["nbr"] in NBRS
    f = build_features(s, dims=dom.dims, action_idx=dom.action_idx, signal_cols=sig, hawkes=hk)
    assert {"hk_S", "hk_lam_ratio", "hk_burst"} <= set(f.columns) and np.isfinite(f.hk_lam_ratio).all()
    assert (f.hk_burst >= 0).all() and (f.hk_burst <= 1).all()
    assert np.allclose(plain["V"], f["V"])                                       # other features untouched


def test_atlas_survival_and_overdue_alarm():
    rng = np.random.default_rng(0)
    rows = []
    for cid in range(40):                       # benign: short excursions that settle
        t = np.arange(200.0)
        x = 0.3 + 0.05 * rng.standard_normal(200)
        for s0 in rng.integers(10, 180, 2):
            x[s0:s0 + rng.integers(3, 8)] += 1.5
        rows.append(pd.DataFrame(dict(client_id=cid, t=t, ewma_d=x)))
    benign = pd.concat(rows, ignore_index=True)
    atlas = BenignAtlas().fit(benign, range(40))
    assert atlas.survival(0.0) == 1.0 and atlas.survival(2.0) >= atlas.survival(20.0)
    t = np.arange(60.0)                         # a drift that never settles
    x = np.where(t > 10, 1.8, 0.3)
    f = pd.DataFrame(dict(client_id=0, t=t, ewma_d=x))
    out = atlas.features(f)
    assert list(out.columns) == ATLAS and out.atlas_surprise.iloc[-1] > out.atlas_surprise.iloc[14] > 0
    assert (out.overdue_alarm.iloc[:10] == 0).all() and out.overdue_alarm.iloc[-1] > 1


def test_persistence_series():
    f = pd.DataFrame(dict(client_id=[0] * 6, t=range(6)))
    s = [1.0, 5.0, 5.0, 1.0, 5.0, 5.0]
    assert np.allclose(persist_series(s, f, 1), s)
    p3 = persist_series(s, f, 3)
    assert p3.iloc[2] == 1.0 and p3.max() == 1.0                                 # no 3 consecutive high sessions


def test_conformal_p_values_are_valid_under_exchangeability():
    rng = np.random.default_rng(1)                 # validity is marginal: averaged over calibration sets
    hits = {0.05: [], 0.1: [], 0.3: []}
    for _ in range(300):
        p = conformal_p(rng.standard_normal(100), rng.standard_normal(200))
        for a in hits:
            hits[a].append((p <= a).mean())
    for a, h in hits.items():
        assert np.mean(h) <= a + 0.01                                            # P(p <= a) <= a
    assert conformal_p(np.array([1.0, 2.0, 3.0]), np.array([10.0])).item() == 1 / 4   # most extreme: 1/(n+1)


def test_lord_controls_fdr_and_has_power():
    rng = np.random.default_rng(2)
    fdp, power = [], []
    for _ in range(40):
        n = 600
        nonnull = rng.random(n) < 0.2
        p = np.where(nonnull, rng.beta(0.05, 1.0, n), rng.random(n))
        rej = lord_stream(p, alpha=0.2)
        fdp.append((rej & ~nonnull).sum() / max(rej.sum(), 1))
        power.append((rej & nonnull).sum() / max(nonnull.sum(), 1))
    assert np.mean(fdp) <= 0.2 + 0.03 and np.mean(power) > 0.15
    assert not LORDpp(0.2).test(1.0)[0]
    assert benjamini_hochberg(np.array([0.001, 0.9, 0.8]), 0.1).tolist() == [True, False, False]


def test_changepoint_and_onset_inference():
    rng = np.random.default_rng(3)
    x = np.r_[rng.normal(0, 0.3, 30), rng.normal(2, 0.3, 15)]
    assert abs(changepoint(x) - 30) <= 2
    t = np.arange(45.0)
    assert abs(infer_onset(t, x, alert_t=44.0, lookback=45.0) - 30.0) <= 2
    assert infer_onset(t, np.zeros(45), 44.0) == 44.0                            # nothing to find: falls back to the alert
