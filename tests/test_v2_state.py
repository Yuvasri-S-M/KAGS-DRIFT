import numpy as np
import pytest

from kags_drift.simulate import DIMS
from kags_drift.state import ClientState, InvalidEventError


def _stream(state, t, Y, S=None):
    return [state.update(ti, Y[i], None if S is None else S[i]) for i, ti in enumerate(t)]


def _base(rng, n=500, T=120.0):
    t = np.sort(rng.uniform(0, T, n))
    return t, rng.normal(size=(n, len(DIMS)))


def test_precursor_burst_raises_prec_ratio():
    rng = np.random.default_rng(0)
    t, Y = _base(rng)
    S = rng.poisson(0.1, size=(len(t), 3)).astype(float)
    S[(t > 90) & (t < 92)] += 6.0
    out = _stream(ClientState(DIMS), t, Y, S)
    quiet = [o["prec_ratio"] for o, ti in zip(out, t) if o and 50 < ti < 80]
    burst = [o["prec_ratio"] for o, ti in zip(out, t) if o and 90 < ti < 92.5]
    assert max(burst) > 3 * np.mean(quiet) and max(burst) > 3.0


def test_signals_are_validated():
    st = ClientState(DIMS)
    with pytest.raises(InvalidEventError):
        st.update(1.0, np.zeros(len(DIMS)), [-1.0, 0.0, 0.0])
    with pytest.raises(InvalidEventError):
        st.update(1.0, np.zeros(len(DIMS)), [1.0, 0.0, 0.0, 0.0])


def test_creep_grows_for_slow_ratchet_but_not_stationary():
    rng = np.random.default_rng(1)
    t, Y = _base(rng, 700, 160.0)
    flat = [o["creep"] for o in _stream(ClientState(DIMS), t, Y) if o]
    Y2 = Y.copy()
    Y2[:, :4] += (1.2 * np.clip((t - 50) / 80.0, 0, 1))[:, None]       # slow low-amplitude ratchet
    ratchet = [o["creep"] for o in _stream(ClientState(DIMS), t, Y2) if o]
    assert np.mean(ratchet[-100:]) > 2 * np.mean(flat[-100:])


def test_reanchor_makes_a_settled_shift_look_normal():
    rng = np.random.default_rng(2)
    t, Y = _base(rng, 600, 150.0)
    Y[:, :3] += 3.0 * (t > 60)[:, None]                                  # permanent genuine shift
    st = ClientState(DIMS)
    out, before = [], None
    for i, ti in enumerate(t):
        out.append(st.update(ti, Y[i]))
        if ti >= 100 and before is None:
            before = out[-1]["d"]
            st.reanchor()
    after = [o["d"] for o, ti in zip(out, t) if o and ti > 105]
    assert before > 2.0 and np.mean(after) < 1.4 and st.n_reanchors == 1


def test_reanchor_before_warmup_is_rejected():
    st = ClientState(DIMS)
    st.update(0.0, np.zeros(len(DIMS)))
    with pytest.raises(ValueError):
        st.reanchor()


def test_cohort_baseline_scores_from_first_event():
    base = dict(mu=[0.0] * len(DIMS), sd=[1.0] * len(DIMS), L0=1.0, r=0.1)
    st = ClientState(DIMS, baseline=base)
    f = st.update(0.0, np.ones(len(DIMS)) * 3.0)
    assert f is not None and f["d"] > 2.5 and not st.warming_up
