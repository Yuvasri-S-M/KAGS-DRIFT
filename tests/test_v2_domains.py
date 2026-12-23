import hashlib

import numpy as np

from kags_drift.features import build_features
from kags_drift.simulate import ATTACKS, DIMS, DOMAINS, SIGNALS, make_benchmark


def test_legacy_retail_benchmark_and_features_are_unchanged():
    """Regression guard: v1 behavior streams and v1 features must stay byte-identical."""
    s, _ = make_benchmark(40, seed=3, adaptive_cap=2.5)
    h = hashlib.sha256(np.round(s[["client_id", "t"] + DIMS].to_numpy(), 9).tobytes()).hexdigest()
    assert h == "ece7ab6e89a7eedf33eead541fff86c66321f51dcc9c2c817e2a4eb3f46e435a"
    f = build_features(s)
    assert len(f) == 11065
    assert abs(float(np.round(f[["V", "A", "E", "L", "d"]].to_numpy().sum(), 6)) - 53944.860944) < 1e-3


def test_retail_has_precursor_signals_and_attacks_show_recon():
    s, c = make_benchmark(200, seed=5)
    assert set(SIGNALS) <= set(s.columns)
    sig = s[SIGNALS].sum(axis=1)
    att = set(c.loc[c.is_attack, "client_id"])
    pre = []
    for cid in att:
        on = float(c.loc[c.client_id == cid, "onset"].iloc[0])
        g = s[(s.client_id == cid) & (s.t >= on - 5) & (s.t < on)]
        base = s[(s.client_id == cid) & (s.t < 60)]
        pre.append(g[SIGNALS].sum(axis=1).mean() - base[SIGNALS].sum(axis=1).mean())
    assert np.nanmean(pre) > 0.1
    assert sig.min() >= 0


def test_mule_and_pair_domains_are_consistent():
    for name in ("mule", "pair"):
        dom = DOMAINS[name]
        s, c = make_benchmark(150, seed=6, domain=name)
        assert list(dom.dims) == [x for x in s.columns if x in dom.dims]
        assert set(c.domain) == {name}
        a = c[c.is_attack]
        assert (a.cashout > a.onset).all() and set(a.episode) <= ATTACKS
        assert s.t.max() <= dom.T + 1e-9
    assert (make_benchmark(150, seed=6, domain="mule")[1].episode == "atypical_stable").any()
