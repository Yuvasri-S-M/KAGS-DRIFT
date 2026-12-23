"""
Self-exciting precursor model per account (reconnaissance bursts beget bursts).

Failed logins, reset requests and support contacts before a takeover tend to come in bursts. A Hawkes process
models that: intensity(t) = mu + alpha * sum_i exp(-beta (t - t_i)), with branching ratio nbr = alpha / beta
(expected children per event). mu is each account's own precursor rate from its warm-up; beta and nbr are fitted
once, by maximum likelihood on TRAIN accounts, on session-aggregated counts (Poisson likelihood with the exact
integrated intensity per interval). nbr = 0 is the plain-Poisson null: if the fit selects it, there is no
detectable self-excitation in the data and the features add nothing.

Streaming features (state.py, enabled by passing the fitted parameters): hk_S (decayed excitation), hk_lam_ratio
(intensity vs the account's own normal rate), hk_burst (share of intensity due to self-excitation).
"""
from __future__ import annotations

import numpy as np

HAWKES = ["hk_S", "hk_lam_ratio", "hk_burst"]
BETAS = (0.3, 1.0, 3.0, 10.0)           # decay rates per day (memory of ~3 days ... 2.4 hours)
NBRS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9)


def _loglik(series, beta, nbr, base_days):
    ll = 0.0
    for t, n, mu in series:
        S, tp = 0.0, t[0]
        for k in range(len(t)):
            dt = max(t[k] - tp, 1e-3) if k else 0.0
            S_prev = S * np.exp(-beta * dt)
            if k and t[k] - t[0] >= base_days:
                lam = mu * dt + nbr * (1 - np.exp(-beta * dt)) * S_prev
                lam = max(lam, 1e-9)
                ll += n[k] * np.log(lam) - lam
            S = S_prev + n[k]
            tp = t[k]
    return ll


def fit_hawkes(sessions, clients, sig_cols, base_days=30.0, max_entities=150, seed=0):
    ids = clients.loc[clients.split == "train", "client_id"].to_numpy()
    rng = np.random.default_rng(seed)
    if len(ids) > max_entities:
        ids = rng.choice(ids, max_entities, replace=False)
    g = sessions[sessions.client_id.isin(ids)].sort_values(["client_id", "t"])
    series = []
    for _, e in g.groupby("client_id"):
        t, n = e["t"].to_numpy(float), e[list(sig_cols)].to_numpy(float).sum(1)
        w = t - t[0] < base_days
        mu = max(n[w].sum() / max(t[w][-1] - t[0], 1.0) if w.any() else 0.0, 0.01)
        series.append((t, n, mu))
    grid = {(b, r): _loglik(series, b, r, base_days) for b in BETAS for r in NBRS}
    (beta, nbr), best = max(grid.items(), key=lambda kv: kv[1])
    null = max(v for (b, r), v in grid.items() if r == 0.0)
    return dict(beta=float(beta), nbr=float(nbr), loglik_gain_vs_poisson=float(best - null), entities=len(series))
