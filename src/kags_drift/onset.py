"""
Onset inference: when did the takeover (or insider activity) actually begin?

Alerts fire after the change has already started, and fraud labels arrive late (often only at cash-out). Given
an alert time, the onset is estimated as the least-squares change point of the entity's distance series in a
look-back window before the alert. The estimate is useful on its own (how long was the account exposed?) and
for repairing weak labels: training windows can start at the inferred onset instead of a fixed guess.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .detectors import evaluate, fit_gbm


def changepoint(x, min_seg=3):
    n = len(x)
    if n < 2 * min_seg:
        return None
    cs, cs2 = np.cumsum(x), np.cumsum(np.square(x))
    best, bk = np.inf, None
    for k in range(min_seg, n - min_seg + 1):
        l = cs2[k - 1] - cs[k - 1] ** 2 / k
        r = (cs2[-1] - cs2[k - 1]) - (cs[-1] - cs[k - 1]) ** 2 / (n - k)
        if l + r < best:
            best, bk = l + r, k
    return bk


def infer_onset(t, x, alert_t, lookback=40.0):
    m = (t >= alert_t - lookback) & (t <= alert_t)
    tt, xx = t[m], x[m]
    k = changepoint(xx)
    if k is None or xx[k:].mean() <= xx[:k].mean():
        return float(alert_t)
    return float(tt[k])


def onset_study(feats, clients, score, fpr=0.05, lookback=40.0, col="d"):
    """On TEST attackers detected inside their window: error of the inferred onset vs the naive 'onset = alert time'."""
    cm = clients.set_index("client_id")
    f = feats[["client_id", "t", col]].assign(score=np.asarray(score, float))
    mx = f.groupby("client_id")["score"].max()
    thr = float(np.quantile(mx.reindex(cm.index[(cm.split == "val") & (~cm.is_attack)]).dropna(), 1 - fpr))
    rows = []
    for cid, r in cm[(cm.split == "test") & cm.is_attack].iterrows():
        g = f[f.client_id == cid]
        hit = g[(g.t >= r.onset) & (g.t <= r.cashout) & (g.score > thr)]
        if not len(hit):
            continue
        at = float(hit.t.iloc[0])
        est = infer_onset(g.t.to_numpy(), g[col].to_numpy(), at, lookback)
        rows.append(dict(client_id=cid, true_onset=r.onset, alert_t=at, inferred_onset=est,
                         err_inferred=abs(est - r.onset), err_naive=at - r.onset))
    d = pd.DataFrame(rows)
    summ = dict(detected=len(d))
    if len(d):
        summ.update(median_err_inferred=float(d.err_inferred.median()), median_err_naive=float(d.err_naive.median()),
                    within_2d_inferred=float((d.err_inferred <= 2).mean()), within_2d_naive=float((d.err_naive <= 2).mean()))
    return d, summ


def weak_label_experiment(feats, clients, cols, seed=0, fpr=0.05, W=14.0, lookback=40.0, col="d"):
    """Training with delayed labels: only the confirmation time (cash-out) is known. Compare training windows
    that are (oracle) the true onset..cash-out, (naive) the last W days before confirmation, (inferred) the change
    point of the distance series before an unsupervised alert."""
    tr_ben = clients.loc[(clients.split == "train") & (~clients.is_attack), "client_id"]
    m = feats[feats.client_id.isin(tr_ben)].groupby("client_id")["ewma_d"].max()
    thr_u = float(np.quantile(m, 0.95))
    tr_att = clients[(clients.split == "train") & clients.is_attack]
    naive, inferred = clients.copy(), clients.copy()
    errs = []
    for cid, r in tr_att.set_index("client_id").iterrows():
        g = feats[feats.client_id == cid]
        naive.loc[naive.client_id == cid, "onset"] = max(r.cashout - W, 0.0)
        w = g[(g.t >= r.cashout - 60) & (g.t <= r.cashout) & (g.ewma_d > thr_u)]
        at = float(w.t.iloc[0]) if len(w) else r.cashout - W
        est = min(infer_onset(g.t.to_numpy(), g[col].to_numpy(), at, lookback), r.cashout)
        inferred.loc[inferred.client_id == cid, "onset"] = est
        errs.append((abs(est - r.onset), abs(max(r.cashout - W, 0.0) - r.onset)))
    scores = {}
    for name, c in (("oracle onset labels", clients), ("naive window (last W days before confirmation)", naive),
                    ("inferred-onset window", inferred)):
        g = fit_gbm(feats, c, cols, seed)
        scores[name] = pd.Series(g.predict_proba(feats[cols])[:, 1], index=feats.index).groupby(
            feats["client_id"]).transform(lambda s: s.rolling(3, min_periods=1).mean())
    res, fp = evaluate(scores, feats, clients, fpr)
    out = []
    for name in scores:
        r = res[res.detector == name]
        out.append(dict(training_labels=name, detection=float((r.detect_before_cashout * r.n).sum() / max(r.n.sum(), 1)),
                        false_alarm=float(fp[(fp.detector == name) & (fp.episode == "ALL non-attack")].false_alarm_rate.iloc[0])))
    e = np.array(errs) if errs else np.zeros((0, 2))
    return pd.DataFrame(out), dict(train_onset_err_inferred=float(np.median(e[:, 0])) if len(e) else np.nan,
                                   train_onset_err_naive=float(np.median(e[:, 1])) if len(e) else np.nan)
