"""v8 time-to-cash-out predictor: how many days are left before the money leaves?

Trained on TRAIN attackers only, on the sessions between takeover onset and cash-out. The target is
log(1 + days remaining). Reported against the simple "always guess the typical remaining time" rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def _window_rows(feats, clients, split):
    cm = clients.set_index("client_id")
    ids = cm.index[(cm.split == split) & cm.is_attack]
    f = feats[feats["client_id"].isin(ids)]
    on, co = f["client_id"].map(cm["onset"]), f["client_id"].map(cm["cashout"])
    m = (f["t"] >= on) & (f["t"] <= co)
    f = f[m]
    return f, (co[m] - f["t"]).clip(lower=0.0)


def fit_eta(feats, clients, cols, seed=0):
    f, rem = _window_rows(feats, clients, "train")
    if len(f) < 50:
        return None
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=4,
                                      l2_regularization=1.0, random_state=seed)
    m.fit(f[cols], np.log1p(rem))
    m.const_ = float(np.median(rem))
    return m


def eval_eta(model, feats, clients, cols):
    """Per attack type: error (days) of the model vs the constant guess, and rank agreement."""
    if model is None:
        return pd.DataFrame()
    f, rem = _window_rows(feats, clients, "test")
    if len(f) == 0:
        return pd.DataFrame()
    cm = clients.set_index("client_id")
    pred = np.expm1(model.predict(f[cols]))
    f = f.assign(rem=rem.to_numpy(), pred=pred, ep=f["client_id"].map(cm["episode"]).to_numpy())
    rows = []
    for ep, g in list(f.groupby("ep")) + [("ALL attacks", f)]:
        rho = g[["rem", "pred"]].corr(method="spearman").iloc[0, 1] if len(g) > 2 else np.nan
        rows.append(dict(attack=ep, sessions=len(g),
                         mae_days_model=float((g.pred - g.rem).abs().mean()),
                         mae_days_constant=float((model.const_ - g.rem).abs().mean()),
                         rank_corr=float(rho)))
    return pd.DataFrame(rows)
