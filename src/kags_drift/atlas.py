"""
Benign-drift atlas and the overdue-to-settle alarm.

Genuine life events and travel push a customer away from their baseline and then SETTLE; takeovers persist or
keep ratcheting. The atlas learns, from benign TRAIN entities only, how long a benign excursion from baseline
lasts (a Kaplan-Meier survival curve over excursion durations, censoring excursions still running when the data
ends). For an excursion in progress, the alarm score is how surprising its age is for a benign one:
  atlas_surprise = -log S_benign(age),   overdue_alarm = atlas_surprise * (current level / excursion peak)
so a drift that is both older than benign drifts usually are AND not settling scores high.

Strictly causal per entity. An excursion starts when the entity's EWMA distance exceeds ``up`` (a high quantile
of benign EWMA distances) and ends when it falls below ``down_frac * up``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ATLAS = ["atlas_age", "atlas_surprise", "atlas_ratio", "atlas_overdue", "overdue_alarm"]


def _excursions(t, x, up, down):
    out, start, peak, in_ex = [], 0, 0.0, False
    for i in range(len(x)):
        if not in_ex and x[i] > up:
            in_ex, start, peak = True, i, x[i]
        elif in_ex:
            peak = max(peak, x[i])
            if x[i] < down:
                out.append((t[i] - t[start], True, peak))
                in_ex = False
    if in_ex:
        out.append((t[-1] - t[start], False, peak))            # censored: still going at the end of the data
    return out


class BenignAtlas:
    def __init__(self, up_q=0.90, down_frac=0.8, col="ewma_d"):
        self.up_q, self.down_frac, self.col = up_q, down_frac, col

    def fit(self, feats, benign_ids):
        sub = feats[feats.client_id.isin(benign_ids)]
        self.up = float(np.quantile(sub[self.col], self.up_q))
        self.down = self.down_frac * self.up
        ex = []
        for _, g in sub.groupby("client_id"):
            ex += _excursions(g["t"].to_numpy(float), g[self.col].to_numpy(float), self.up, self.down)
        self.n_excursions = len(ex)
        d = np.array([e[0] for e in ex]) if ex else np.array([1.0])
        o = np.array([e[1] for e in ex]) if ex else np.array([True])
        order = np.argsort(d)
        d, o = d[order], o[order]
        _at_risk, S, ts, ss = len(d), 1.0, [], []
        for u in np.unique(d[o]):
            ev = int(((d == u) & o).sum())
            risk = int((d >= u).sum())
            S *= 1 - ev / max(risk, 1)
            ts.append(u)
            ss.append(S)
        self.km_t, self.km_s = np.array(ts), np.array(ss)
        self.floor = 1.0 / (len(d) + 1)
        self.median_duration = float(np.median(d[o])) if o.any() else float(np.median(d))
        return self

    def survival(self, age):
        i = np.searchsorted(self.km_t, age, side="right") - 1
        return 1.0 if i < 0 else max(float(self.km_s[i]), self.floor)

    def features(self, feats):
        n = len(feats)
        out = {c: np.zeros(n) for c in ATLAS}
        t, x = feats["t"].to_numpy(float), feats[self.col].to_numpy(float)
        for idx in feats.groupby("client_id").indices.values():
            in_ex, start, peak = False, 0.0, 0.0
            for i in idx:
                if not in_ex and x[i] > self.up:
                    in_ex, start, peak = True, t[i], x[i]
                elif in_ex:
                    peak = max(peak, x[i])
                    if x[i] < self.down:
                        in_ex = False
                if in_ex:
                    age = t[i] - start
                    sur = -np.log(self.survival(age))
                    ratio = x[i] / max(peak, 1e-9)
                    out["atlas_age"][i], out["atlas_surprise"][i], out["atlas_ratio"][i] = age, sur, ratio
                    out["atlas_overdue"][i] = max(0.0, age - self.median_duration)
                    out["overdue_alarm"][i] = sur * ratio
        return pd.DataFrame(out, index=feats.index)
