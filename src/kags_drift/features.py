"""Batch feature building. Uses the same causal ClientState as live scoring (no train/serve skew)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulate import DIMS, SIGNALS
from .state import ClientState

BASE_DAYS = 30.0


def warmup_sd_prior(sessions, dims, base_days=30.0, min_baseline=10):
    """Cohort prior for per-person baseline spread: root of the mean WITHIN-person variance of each channel over
    everyone's warm-up window. Uses warm-up data only and no labels."""
    var, n = np.zeros(len(dims)), 0
    for _, g in sessions.sort_values(["client_id", "t"]).groupby("client_id"):
        w = g[g["t"] - g["t"].iloc[0] < base_days]
        if len(w) >= min_baseline:
            var += w[list(dims)].to_numpy(float).var(0)
            n += 1
    return np.sqrt(var / max(n, 1)) + 1e-3


def cohort_baseline(sessions, clients, dims, signals=(), until_day=20.0):
    """Baseline for entities without their own history (new accounts): mean/std of typical (benign)
    training entities over their first ``until_day`` days, plus the distance statistics under it."""
    dims = list(dims)
    ids = clients.loc[(clients.split == "train") & (clients.episode == "benign"), "client_id"]
    g = sessions[sessions.client_id.isin(ids) & (sessions.t < until_day)]
    Y = g[dims].to_numpy()
    mu, sd = Y.mean(0), Y.std(0) + 1e-6
    d = np.sqrt((((Y - mu) / sd) ** 2).mean(1))
    sig = list(signals)
    prec = float(g[sig].sum(axis=1).mean()) if sig else 0.2
    return dict(mu=mu.tolist(), sd=sd.tolist(), L0=float(d.mean()), r=float(max(d.var(), 1e-3)),
                prec_base=prec)


def build_features(sessions: pd.DataFrame, dims=DIMS, action_idx=(3, 4), base_days=BASE_DAYS,
                   baseline=None, signal_cols=None, ext=False, robust_baseline=False, tau_circ=12.0, hawkes=None,
                   sd_prior=None, prior_n=10.0) -> pd.DataFrame:
    """sessions: columns client_id, t (days), one column per entry of ``dims`` and optionally the
    precursor signal columns. ``signal_cols=None`` auto-detects them; ``[]`` ignores them.

    Returns one row per *monitored* session: after the entity's own warm-up, or from the first
    session when a cohort ``baseline`` dict is given."""
    dims = list(dims)
    if signal_cols is None:
        signal_cols = [c for c in SIGNALS if c in sessions.columns]
    signal_cols = list(signal_cols)
    rows = []
    for cid, g in sessions.sort_values(["client_id", "t"]).groupby("client_id", sort=True):
        st = ClientState(dims, action_idx=action_idx, base_days=base_days, baseline=baseline,
                         n_signals=max(len(signal_cols), 1), ext=ext, robust_baseline=robust_baseline, tau_circ=tau_circ, hawkes=hawkes,
                         sd_prior=sd_prior, prior_n=prior_n)
        t = g["t"].to_numpy()
        Y = g[dims].to_numpy()
        S = g[signal_cols].to_numpy() if signal_cols else None
        for i in range(len(t)):
            f = st.update(t[i], Y[i], None if S is None else S[i])
            if f is not None:
                f["client_id"], f["t"] = cid, t[i]
                rows.append(f)
    return pd.DataFrame(rows)
