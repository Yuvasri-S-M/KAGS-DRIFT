"""v3 additions: mergeable statistics (CADA), phase-field + circulation features, trimmed baseline,
coupled benchmark. Every v0.1/v0.2 behavior stays pinned by the older tests."""
import numpy as np

from kags_drift.features import build_features, cohort_baseline
from kags_drift.mergeable import (MomentStats, ScalarStats, federated_cohort_baseline,
                                  verify_monoid_laws)
from kags_drift.simulate import DOMAINS, make_benchmark
from kags_drift.state import FULL_V3, ClientState

PAIR3 = DOMAINS["pair3"]


def test_monoid_laws_hold():
    assert verify_monoid_laws(lambda r: MomentStats.from_array(r.normal(size=(20, 4))))
    assert verify_monoid_laws(lambda r: ScalarStats.from_array(r.normal(size=20)))


def test_identity_element():
    a = MomentStats.from_array(np.random.default_rng(0).normal(size=(10, 3)))
    b = a.merge(MomentStats.identity(3))
    assert b.n == a.n and np.allclose(b.s, a.s) and np.allclose(b.ss, a.ss)


def test_federated_baseline_equals_pooled():
    dom = DOMAINS["mule"]
    s, c = make_benchmark(150, seed=2, domain="mule")
    pooled = cohort_baseline(s, c, dom.dims, signals=())
    ids = c.loc[(c.split == "train") & (c.episode == "benign"), "client_id"].to_numpy()
    g = s[s.client_id.isin(ids) & (s.t < 20.0)]
    parts = [g[g.client_id.isin(ch)][list(dom.dims)].to_numpy() for ch in np.array_split(ids, 4)]
    fed = federated_cohort_baseline(parts)
    assert np.allclose(pooled["mu"], fed["mu"]) and np.allclose(pooled["sd"], fed["sd"])
    assert abs(pooled["L0"] - fed["L0"]) < 1e-9 and abs(pooled["r"] - fed["r"]) < 1e-9


def test_extended_features_are_optional_and_streaming_matches_batch():
    s, _ = make_benchmark(30, seed=4, domain="pair3")
    dims, act = list(PAIR3.dims), PAIR3.action_idx
    plain = build_features(s, dims=dims, action_idx=act)
    assert not any(c.startswith(("ph_", "circ_")) for c in plain.columns)      # off by default
    f = build_features(s, dims=dims, action_idx=act, ext=True)
    assert set(FULL_V3) - {"prec_ewma", "prec_ratio"} <= set(f.columns)
    cid = f.client_id.iloc[0]
    g = s[s.client_id == cid].sort_values("t")
    st = ClientState(dims, action_idx=act, ext=True)
    live = [r for r in (st.update(t, y) for t, y in zip(g.t, g[dims].to_numpy())) if r]
    b = f[f.client_id == cid]
    assert len(live) == len(b)
    for col in ("circ_rel", "ph_rho_rel", "ph_coh"):
        assert np.allclose([r[col] for r in live], b[col].to_numpy())
    assert np.allclose(plain["V"].to_numpy(), f["V"].to_numpy())                # old features unchanged


def test_coupling_attack_is_invisible_to_distance_but_visible_to_circulation():
    s, c = make_benchmark(80, seed=5, domain="pair3")
    f = build_features(s, dims=list(PAIR3.dims), action_idx=PAIR3.action_idx, ext=True)
    g = f.merge(c[["client_id", "episode", "onset", "cashout"]], on="client_id")
    co = g[g.episode == "takeover_coupling"]
    on = (co.t >= co.onset) & (co.t <= co.cashout)
    assert abs(co[on].d.mean() - co[~on].d.mean()) < 0.1          # distance does not move
    assert co[on].circ_rel.mean() > 1.1 * co[~on].circ_rel.mean() # circulation does


def test_trimmed_baseline_resists_poisoned_warmup():
    rng = np.random.default_rng(0)
    K = 6
    t = np.sort(rng.uniform(0, 30, 200))
    Y = rng.normal(size=(200, K))
    Y[-12:, :3] += 5.0                                             # attacker already active in warm-up (6%)

    def mu_error(robust):
        st = ClientState([f"c{i}" for i in range(K)], base_days=30.0, robust_baseline=robust)
        for ti, yi in zip(t, Y):
            st.update(ti, yi)
        st.update(31.0, np.zeros(K))
        return float(np.abs(st.mu).max())

    assert mu_error(True) < 0.5 * mu_error(False)
