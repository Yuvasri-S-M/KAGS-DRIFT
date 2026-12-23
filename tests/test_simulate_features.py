import numpy as np

from kags_drift.features import build_features
from kags_drift.simulate import ATTACKS, DIMS, make_benchmark
from kags_drift.state import ClientState


def test_benchmark_labels_are_consistent():
    s, c = make_benchmark(120, seed=3)
    assert set(c.split) == {"train", "val", "test"}
    a = c[c.is_attack]
    assert (a.cashout > a.onset).all() and set(a.episode) <= ATTACKS
    assert c[~c.is_attack].onset.isna().all()
    assert {"client_id", "t", *DIMS} <= set(s.columns)


def test_batch_features_match_streaming():
    s, _ = make_benchmark(30, seed=4)
    f = build_features(s)
    cid = f.client_id.iloc[0]
    g = s[s.client_id == cid].sort_values("t")
    st = ClientState(DIMS)
    live = [r for r in (st.update(t, y) for t, y in zip(g.t, g[DIMS].to_numpy())) if r]
    b = f[f.client_id == cid]
    assert len(live) == len(b)
    assert np.allclose([r["V"] for r in live], b["V"].to_numpy())
    assert np.allclose([r["E"] for r in live], b["E"].to_numpy())
