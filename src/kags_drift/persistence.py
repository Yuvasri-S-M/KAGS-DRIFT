"""
Persistence statistic, conformal p-values that stay valid under genuine drift, and online FDR control.

* persistence: an entity is only suspicious if its score stays above a level for m consecutive monitored sessions.
  persist(score)_t = min(score_{t-m+1..t}); an entity's statistic is the max of that over its monitored period.
* conformal p-value: p = (1 + #{calibration entities with statistic >= s}) / (n + 1). The calibration set is
  BENIGN entities INCLUDING their genuine drift (life events, travel), so under exchangeability a benign entity
  gets P(p <= a) <= a even though genuine drift is present: that is the guarantee, and it is checked empirically.
* LORD++ (Ramdas et al. 2017): online false-discovery-rate control over a stream of such p-values (independent
  p-values assumed). Caps the expected SHARE of false alerts among alerts rather than the per-person false-alarm rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def persist_series(score, feats, m):
    """Per-entity rolling minimum over the last m monitored sessions (m=1 returns the score unchanged)."""
    s = pd.Series(np.asarray(score, float), index=feats.index)
    return s.groupby(feats["client_id"]).transform(lambda x: x.rolling(m, min_periods=m).min().fillna(x.cummin()))


def entity_stat(score, feats):
    return pd.Series(np.asarray(score, float), index=feats.index).groupby(feats["client_id"]).max()


def conformal_p(null_stats, stats):
    null = np.sort(np.asarray(null_stats, float))
    ge = len(null) - np.searchsorted(null, np.asarray(stats, float), side="left")
    return (1.0 + ge) / (len(null) + 1.0)


def _gamma(j):
    j = np.asarray(j, float)
    return 0.07720838 * np.log(np.maximum(j, 2)) / (j * np.exp(np.sqrt(np.log(np.maximum(j, 1)))))


class LORDpp:
    def __init__(self, alpha=0.2, w0=None):
        self.alpha, self.w0 = alpha, alpha / 2 if w0 is None else w0
        self.t, self.rej = 0, []

    def test(self, p):
        t = self.t + 1
        a = float(_gamma(t) * self.w0)
        if self.rej:
            a += (self.alpha - self.w0) * float(_gamma(t - self.rej[0]))
            a += self.alpha * float(sum(_gamma(t - tau) for tau in self.rej[1:]))
        self.t = t
        r = bool(p <= a)
        if r:
            self.rej.append(t)
        return r, a


def lord_can_reject(n_null, alpha=0.2):
    """LORD++ with no earlier rejections tests at level gamma_1 * alpha/2 and the level only falls afterwards, so if the
    smallest possible conformal p-value 1/(n_null+1) is above it, no alarm can ever be raised: a size limit."""
    return 1.0 / (n_null + 1) <= float(_gamma(1)) * alpha / 2


def lord_stream(pvals, alpha=0.2):
    l = LORDpp(alpha)
    return np.array([l.test(p)[0] for p in pvals])


def benjamini_hochberg(pvals, alpha=0.2):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    ok = p[order] <= alpha * (np.arange(1, len(p) + 1) / len(p))
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    out = np.zeros(len(p), bool)
    out[order[:k]] = True
    return out


def fdr_study(feats, clients, score, m=5, alpha=0.2, fpr=0.05):
    """Alarm decisions on TEST entities from one session-level score, under several rules."""
    cm = clients.set_index("client_id")
    rows = []
    for mm in sorted({1, m}):
        st = entity_stat(persist_series(score, feats, mm), feats)
        null = st.loc[cm.index[(cm.split == "val") & (~cm.is_attack)].intersection(st.index)]
        te = cm[cm.split == "test"].index.intersection(st.index)
        end = feats.groupby("client_id")["t"].max().loc[te]
        order = end.sort_values(kind="stable").index                    # entities decided as their monitoring ends
        p = pd.Series(conformal_p(null.to_numpy(), st.loc[order].to_numpy()), index=order)
        y = cm.loc[order, "is_attack"].to_numpy()
        rules = {f"fixed per-person threshold (FPR {fpr:.0%})": p.to_numpy() <= fpr + 1e-12,
                 f"LORD++ online FDR {alpha:.0%}": lord_stream(p.to_numpy(), alpha),
                 f"Benjamini-Hochberg FDR {alpha:.0%} (offline reference)": benjamini_hochberg(p.to_numpy(), alpha)}
        for name, rej in rules.items():
            tp, fp = int((rej & y).sum()), int((rej & ~y).sum())
            rows.append(dict(persistence_m=mm, rule=name, null_size=len(null), alarms=tp + fp, true=tp, false=fp,
                             fdp=fp / max(tp + fp, 1), power=tp / max(int(y.sum()), 1),
                             benign_alarm_rate=fp / max(int((~y).sum()), 1)))
    return pd.DataFrame(rows)
