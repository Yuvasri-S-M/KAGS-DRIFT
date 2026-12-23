"""
Threshold hugging: an attacker who knows (or estimates) the alarm line keeps the detector's score just under it.

The problem and two classic cures come from control-systems security: stealthy attacks that hold the detection
statistic below the threshold, randomised (moving-target) thresholds, and game-theoretic threshold choice. What is built
here for per-entity behaviour drift, and measured against an attacker that is calibrated to hide:

1. SIGNATURE (HugBand). A benign entity's score rarely sits in the narrow band [lam*T, T) just under the alarm line for
   long. Features: hug_dwell (consecutive sessions in the band), hug_share (share of the last W sessions in it), hug_flat
   (how tightly the score clings to a level inside the band), hug_ratchet (slow upward creep while under the line) and
   hug_surprise = -log S_benign(dwell), the benign survival curve of band dwell times (Kaplan-Meier on train entities).
2. RANDOMISED THRESHOLD. The alarm level is T * exp(sigma * eps_t) with a secret per-entity, per-session eps_t, with T
   re-calibrated so benign entities still alarm at the target rate. An attacker hugging the NOMINAL line crosses a low draw
   sooner or later: the longer it hugs, the likelier it is caught, so dwelling becomes costly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HUG = ["hug_dwell", "hug_share", "hug_flat", "hug_ratchet", "hug_surprise"]


class HugBand:
    def __init__(self, lam=0.75, window=8):
        self.lam, self.window = lam, window

    def fit(self, feats, benign_ids, col, T):
        self.T, self.lo = float(T), self.lam * float(T)
        durs, obs = [], []
        sub = feats[feats.client_id.isin(benign_ids)]
        for _, g in sub.groupby("client_id"):
            x, run = g[col].to_numpy(float), 0
            for v in x:
                if self.lo <= v < self.T:
                    run += 1
                else:
                    if run:
                        durs.append(run)
                        obs.append(True)
                    run = 0
            if run:
                durs.append(run)
                obs.append(False)
        d = np.array(durs) if durs else np.array([1])
        o = np.array(obs) if obs else np.array([True])
        S, ts, ss = 1.0, [], []
        for u in np.unique(d[o]):
            ev = int(((d == u) & o).sum())
            S *= 1 - ev / max(int((d >= u).sum()), 1)
            ts.append(u)
            ss.append(S)
        self.km_t, self.km_s, self.floor = np.array(ts), np.array(ss), 1.0 / (len(d) + 1)
        return self

    def survival(self, n):
        i = np.searchsorted(self.km_t, n, side="right") - 1
        return 1.0 if i < 0 else max(float(self.km_s[i]), self.floor)

    def features(self, feats, col):
        N = len(feats)
        out = {c: np.zeros(N) for c in HUG}
        x = feats[col].to_numpy(float)
        width = max(self.T - self.lo, 1e-9)
        for idx in feats.groupby("client_id").indices.values():
            run = 0
            for k, i in enumerate(idx):
                inb = self.lo <= x[i] < self.T
                run = run + 1 if inb else 0
                w = x[idx[max(0, k - self.window + 1): k + 1]]
                out["hug_share"][i] = float(((w >= self.lo) & (w < self.T)).mean())
                if inb:
                    seg = x[idx[k - run + 1: k + 1]][-self.window:]
                    out["hug_dwell"][i] = run
                    out["hug_flat"][i] = float(1.0 - min(seg.std() / width, 1.0))
                    if len(seg) > 2:
                        out["hug_ratchet"][i] = float(max(np.polyfit(np.arange(len(seg)), seg, 1)[0], 0.0) / width)
                    out["hug_surprise"][i] = -np.log(self.survival(run))
        return pd.DataFrame(out, index=feats.index)


# ------------------------------------------------------------------------------ randomised threshold
def _eps(client_id, n, sigma, secret):
    return np.random.default_rng([int(secret), int(client_id)]).normal(0.0, sigma, n)


def random_flags(feats, score, T, sigma, secret=12345):
    """Session-level alarms for score > T*exp(sigma*eps), eps secret per entity and session."""
    s = np.asarray(score, float)
    flag = np.zeros(len(feats), bool)
    for cid, idx in feats.groupby("client_id").indices.items():
        flag[idx] = s[idx] > T * np.exp(_eps(cid, len(idx), sigma, secret))
    return pd.Series(flag, index=feats.index)


def entity_alarm_rate(feats, flags, ids):
    f = flags.groupby(feats["client_id"]).max()
    return float(f.reindex(ids).fillna(False).astype(bool).mean())


def calibrate_random_T(feats, score, benign_val_ids, sigma, fpr, secret=12345, iters=30):
    """T such that benign entities raise at least one randomised alarm at the target rate (bisection)."""
    s = np.asarray(score, float)
    lo, hi = float(np.nanmin(s)) + 1e-9, float(np.nanmax(s)) * 3 + 1e-9
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        r = entity_alarm_rate(feats, random_flags(feats, s, mid, sigma, secret), benign_val_ids)
        lo, hi = (mid, hi) if r > fpr else (lo, mid)
    return float(hi)

# ---------------------------------------------------------------------------------------------------
# v10 companion: threshold-proximity statistic (kept in this file so old imports of HUG / HugBand still work)
#
# The idea: an entity whose risk score DWELLS in the headroom just under the alarm threshold, below it, for far
# longer than genuine same-age entities and with less variability, may be managing its score to avoid the alarm.
# Works on ANY risk score. Everything is causal. NOTE: tested on simulated data it did NOT separate attackers
# (see attorney_brief.md section 3), so treat it as an experimental feature, not a proven claim element.
# ---------------------------------------------------------------------------------------------------
TPD = ["tpd_dwell", "tpd_spread", "tpd_ceiling", "tpd_rare_dwell", "tpd_rare_spread", "tpd_evidence"]


class ThresholdProximity:
    def __init__(self, win=12, lam=0.2, age_step=30.0, max_age=420.0, null_cap=4000, seed=0):
        self.win, self.lam = int(win), float(lam)
        self.age_step, self.max_age, self.null_cap, self.seed = float(age_step), float(max_age), int(null_cap), seed
        self.edges = np.arange(self.age_step, self.max_age + self.age_step, self.age_step)
        self.tau = None

    def _age(self, feats):
        t0 = feats.groupby("client_id")["t"].transform("min")
        return np.clip(np.digitize((feats["t"] - t0).to_numpy(), self.edges), 0, len(self.edges))

    def _raw(self, feats, s, b):
        n = len(feats)
        lo = self.level[b] + self.lam * (self.tau - self.level[b])
        inb = ((s >= lo) & (s < self.tau)).astype(float)
        dwell, spread, ceil = np.zeros(n), np.zeros(n), np.zeros(n)
        W = self.win
        for _, idx in feats.groupby("client_id").indices.items():
            x = pd.Series(s[idx])
            dwell[idx] = pd.Series(inb[idx]).rolling(W, min_periods=3).mean().fillna(0.0).to_numpy()
            spread[idx] = x.rolling(W, min_periods=3).std().fillna(np.nan).to_numpy()
            ceil[idx] = (x.rolling(W, min_periods=1).max() < self.tau).astype(float).to_numpy()
        return dwell, spread, ceil

    def fit(self, feats, score, genuine_ids, tau):
        """Learn the age-matched genuine cohort curves of the score. ``tau`` = alarm threshold of ``score``."""
        self.tau = float(tau)
        m = feats["client_id"].isin(set(genuine_ids)).to_numpy()
        f, s = feats[m], np.asarray(score)[m]
        b = self._age(f)
        nb = len(self.edges) + 1
        self.level = np.full(nb, float(np.median(s)))
        for k in range(nb):
            if (b == k).sum() >= 30:
                self.level[k] = float(np.median(s[b == k]))
        dwell, spread, _ = self._raw(f, s, b)
        rng = np.random.default_rng(self.seed)
        self.null = {"dwell": [None] * nb, "spread": [None] * nb}
        for k in range(nb):
            sel = np.where(b == k)[0]
            if len(sel) < 30:
                continue
            if len(sel) > self.null_cap:
                sel = rng.choice(sel, self.null_cap, replace=False)
            for name, arr in (("dwell", dwell), ("spread", spread)):
                v = arr[sel]
                v = np.sort(v[np.isfinite(v)])
                self.null[name][k] = v if len(v) >= 30 else None
        return self

    def _rare(self, x, b, name, upper):
        out = np.zeros(len(x))
        for k in np.unique(b):
            v = self.null[name][k]
            if v is None:
                continue
            sel = b == k
            xs = x[sel]
            cnt = len(v) - np.searchsorted(v, xs, side="left") if upper else np.searchsorted(v, xs, side="right")
            out[sel] = np.where(np.isfinite(xs), -np.log((cnt + 1.0) / (len(v) + 1.0)), 0.0)
        return out

    def transform(self, feats, score):
        if self.tau is None:
            raise ValueError("call fit() first")
        s = np.asarray(score, dtype=float)
        b = self._age(feats)
        dwell, spread, ceil = self._raw(feats, s, b)
        rd, rs = self._rare(dwell, b, "dwell", True), self._rare(spread, b, "spread", False)
        out = pd.DataFrame({"tpd_dwell": dwell, "tpd_spread": np.nan_to_num(spread, nan=0.0), "tpd_ceiling": ceil,
                            "tpd_rare_dwell": rd, "tpd_rare_spread": rs, "tpd_evidence": (rd + rs) * ceil},
                           index=feats.index)
        return out


def score_threshold(feats, score, genuine_val_ids, fpr):
    """Alarm threshold of a score, set the same way the evaluator sets it: the (1-fpr) quantile of the per-entity
    maximum over genuine VALIDATION entities."""
    mx = pd.Series(np.asarray(score), index=feats.index).groupby(feats["client_id"]).max()
    return float(np.quantile(mx.reindex(list(genuine_val_ids)).dropna(), 1 - fpr))


def fuse(primary, hugging, feats, genuine_val_ids, fpr):
    """'Primary alarm OR hugging alarm': each score is divided by its own half-budget threshold, then the larger is taken."""
    out = []
    for sc in (primary, hugging):
        q = score_threshold(feats, sc, genuine_val_ids, fpr / 2.0)
        out.append(np.asarray(sc, dtype=float) / max(q, 1e-9))
    return pd.Series(np.maximum(out[0], out[1]), index=feats.index)
