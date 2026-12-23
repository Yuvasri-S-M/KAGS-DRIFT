import numpy as np
import pytest

from kags_drift.simulate import DIMS
from kags_drift.state import ClientState, InvalidEventError, OutOfOrderError, kalman_step


def _feed(state, t, Y):
    return [state.update(ti, yi) for ti, yi in zip(t, Y)]


def test_warmup_then_features():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 60, 120))
    Y = rng.normal(size=(120, len(DIMS)))
    st = ClientState(DIMS)
    out = _feed(st, t, Y)
    assert all(o is None for o, ti in zip(out, t) if ti - t[0] < 30)
    scored = [o for o in out if o is not None]
    assert scored and {"d", "L", "V", "A", "E", "settle_ratio"} <= set(scored[0])
    assert not st.warming_up


def test_stationary_input_has_near_zero_velocity():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 120, 400))
    Y = rng.normal(size=(400, len(DIMS)))
    out = [o for o in _feed(ClientState(DIMS), t, Y) if o is not None]
    assert abs(np.mean([o["V"] for o in out])) < 0.05
    assert np.mean([abs(o["Vz"]) < 3 for o in out]) > 0.9


def test_sustained_shift_gives_positive_velocity_then_settles():
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0, 120, 500))
    Y = rng.normal(size=(500, len(DIMS)))
    ramp = np.clip((t - 60) / 5.0, 0, 1)
    Y[:, :3] += 4.0 * ramp[:, None]
    out = _feed(ClientState(DIMS), t, Y)
    during = [o["V"] for o, ti in zip(out, t) if o and 60 < ti < 64]
    late = [o["V"] for o, ti in zip(out, t) if o and 100 < ti < 120]
    assert max(during) > 0.3
    assert abs(np.mean(late)) < 0.1


def test_rejects_bad_events():
    st = ClientState(DIMS)
    st.update(1.0, np.zeros(len(DIMS)))
    with pytest.raises(OutOfOrderError):
        st.update(0.5, np.zeros(len(DIMS)))
    with pytest.raises(InvalidEventError):
        st.update(2.0, np.zeros(3))
    with pytest.raises(InvalidEventError):
        st.update(2.0, np.full(len(DIMS), np.nan))


def test_kalman_tracks_constant_velocity():
    x, P = np.array([0.0, 0.0, 0.0]), np.eye(3)
    for k in range(1, 200):
        x, P = kalman_step(x, P, 0.5, 2.0 * 0.5 * k, 0.01, 1e-3)
    assert abs(x[1] - 2.0) < 0.2
