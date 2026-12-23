"""v8: threshold-hugging signature, randomised threshold, channel/path/direction features, extra heads, red-team calibration."""
import numpy as np
import pandas as pd

from kags_drift.cert_data import make_sample
from kags_drift.cert_lake import ensure_gold
from kags_drift.cert_run import cross_validate, make_domain, summarize
from kags_drift.channels import CHAN, channel_features
from kags_drift.hugging import HUG, HugBand, calibrate_random_T, entity_alarm_rate, random_flags
from kags_drift.redteam import calibrate_evader
from kags_drift.simulate import DOMAINS

QUIET = lambda *_: None


def _benign(n=60, length=150, seed=0):
    rng = np.random.default_rng(seed)
    return pd.concat([pd.DataFrame(dict(client_id=i, t=np.arange(float(length)), s=np.abs(rng.normal(0.3, 0.2, length))))
                      for i in range(n)], ignore_index=True)


def test_hug_signature_separates_hugging_from_benign():
    f = _benign()
    hb = HugBand().fit(f, range(60), "s", T=1.0)
    hug = pd.DataFrame(dict(client_id=99, t=np.arange(40.0), s=np.r_[np.full(10, 0.3), 0.9 + 0.003 * np.arange(30)]))
    o = hb.features(hug, "s")
    assert list(o.columns) == HUG and o.hug_dwell.iloc[-1] == 30 and o.hug_surprise.iloc[-1] > 3
    assert hb.features(f, "s").hug_dwell.mean() < 0.1 and (o.hug_dwell.iloc[:10] == 0).all()


def test_randomised_threshold_is_calibrated_and_punishes_long_hugging():
    f = _benign(n=80, seed=1)
    ids = list(range(80))
    T = calibrate_random_T(f, f.s, ids, sigma=0.3, fpr=0.1)
    assert abs(entity_alarm_rate(f, random_flags(f, f.s, T, 0.3), ids) - 0.1) < 0.07
    rates = []
    for L in (1, 10):                            # an attacker holding the score at 0.97 of the nominal line
        h = pd.concat([pd.DataFrame(dict(client_id=1000 + i, t=np.arange(float(L)), s=np.full(L, 0.97 * T))) for i in range(300)])
        rates.append(entity_alarm_rate(h, random_flags(h, h.s, T, 0.3), list(range(1000, 1300))))
    assert rates[1] > rates[0] + 0.3             # dwelling longer under the line gets caught more often (about 0.46 -> 1.0)


def test_channel_features_distinguish_straight_from_wandering_and_single_from_broad():
    dims = ["a", "b", "c", "d"]
    t = np.arange(40.0)
    straight = pd.DataFrame({f"z_{d}": 0.15 * t for d in dims})
    single = pd.DataFrame({"z_a": 0.15 * t, **{f"z_{d}": 0.0 * t for d in dims[1:]}})
    rng = np.random.default_rng(0)
    walk = pd.DataFrame({f"z_{d}": rng.normal(0, 1, 40) for d in dims})
    frames = []
    for i, df in enumerate((straight, single, walk)):
        frames.append(df.assign(client_id=i, t=t))
    f = pd.concat(frames, ignore_index=True)
    c = channel_features(f, dims)
    last = c.groupby(f.client_id).tail(1).reset_index(drop=True)
    assert list(c.columns) == CHAN
    assert last.path_eff_20[0] > 0.9 and last.path_eff_20[2] < 0.5
    assert last.agree_conc[1] > 0.99 > last.agree_conc[0] and last.agree_breadth[0] > last.agree_breadth[1]


def test_oracle_evader_calibration_finds_the_largest_hiding_scale():
    dom = DOMAINS["retail"]

    class Fake:                                   # score grows with the displacement the attacker keeps
        def __init__(self):
            self.dom = dom

        def run(self, df):
            d = np.abs(df[list(dom.dims)].to_numpy()).mean(1)
            return pd.DataFrame(dict(client_id=df.client_id.to_numpy(), t=df.t.to_numpy(), s1=pd.Series(d).rolling(5, min_periods=1).mean()))
    p = Fake()
    g_hi, f_hi, m_hi, ok_hi = calibrate_evader(p, 5, "takeover_abrupt", 3, "s1", line=10.0)
    g_lo, f_lo, m_lo, ok_lo = calibrate_evader(p, 5, "takeover_abrupt", 3, "s1", line=0.9)
    assert g_hi == 1.0 and ok_hi                  # a line this high needs no restraint
    assert g_lo < g_hi                            # a lower line forces the attacker to hold back


def test_cert_cv_with_v8_features_runs(tmp_path):
    make_sample(str(tmp_path), n_users=60, n_days=170, seed=3, hard=False)
    s, c, _ = ensure_gold(str(tmp_path), rebuild=True, min_days=40, log=QUIET)
    res = cross_validate(s, c, make_domain(), folds=3, fpr=0.1, seed=3, v8=True, log=QUIET)
    summ = summarize(res).set_index("detector")
    assert {"GBM + channels/path/direction", "GBM + hug band (EWMA distance)", "GBM + channels + hug band"} <= set(summ.index)
    assert np.isfinite(summ.auc_mean).all()
