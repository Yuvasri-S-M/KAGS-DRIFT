"""v9 cohort-conditional maturation model: catching an account that matures "too cleanly".

Every genuine new account matures in a noisy, irregular way. A synthetic identity that is being cultivated is
managed by one operator, so it tends to be too smooth, too regular and too steady. This module measures that
against what genuine accounts of the SAME AGE look like (a cohort curve), not against the account's own history
(a synthetic account has no genuine history to drift away from).

Per session (all causal, a row only looks at the past):
  mat_dev         how far the smoothed behaviour is from the cohort maturation curve at this age (cohort-spread units)
  mat_vel         velocity of that deviation (fast EMA minus slow EMA): the kinematic part
  mat_clean       log(recent spread / cohort median spread at this age); negative = cleaner than genuine
  mat_cad         log(recent session-timing variation / cohort median at this age); negative = more regular
  mat_rare_clean  -log p, p = share of genuine same-age accounts that are at least this clean   (age-conditional rarity)
  mat_rare_cad    same for session-timing regularity
  mat_rare_dev    -log p for being at least this far from the maturation curve
  mat_rare_all    rare_clean + rare_cad: "too clean AND too regular", the headline signal
  mat_innov       (helper, not a model feature) session-level surprise energy, used to date the cultivation start

``infer_cultivation_start`` repairs late labels: the bank confirms the bust-out long after the cultivation began, so
the start is found afterwards as the point where the variance of ``mat_innov`` drops.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAT = ["mat_dev", "mat_vel", "mat_clean", "mat_cad", "mat_rare_clean", "mat_rare_cad", "mat_rare_dev", "mat_rare_all"]


def _ewm_path(Z, t, tau):
    ez, e = np.zeros_like(Z), np.zeros(Z.shape[1])
    for i in range(len(t)):
        dt = t[i] - t[i - 1] if i else 1.0
        a = np.exp(-max(dt, 1e-4) / tau)
        e = a * e + (1 - a) * Z[i]
        ez[i] = e
    return ez


class MaturationModel:
    def __init__(self, dims, win=15, tau_ez=5.0, age_step=15.0, max_age=360.0, null_cap=4000, seed=0):
        self.dims, self.win, self.tau_ez = list(dims), int(win), float(tau_ez)
        self.age_step, self.max_age, self.null_cap, self.seed = float(age_step), float(max_age), int(null_cap), seed
        self.edges = np.arange(self.age_step, self.max_age + self.age_step, self.age_step)
        self.fitted = False

    # ---- raw (un-normalised) per-session quantities -------------------------------------------------------------
    def _raw(self, feats):
        zc = ["z_" + d for d in self.dims]
        n = len(feats)
        age = np.zeros(n)
        clean, cad, ez_all, innov = np.full(n, np.nan), np.full(n, np.nan), np.zeros((n, len(zc))), np.zeros(n)
        W = self.win
        for _, idx in feats.groupby("client_id").indices.items():
            g = feats.iloc[idx]
            t, Z = g["t"].to_numpy(), g[zc].to_numpy()
            ez = _ewm_path(Z, t, self.tau_ez)
            prev = np.vstack([np.zeros((1, Z.shape[1])), ez[:-1]])
            innov[idx] = ((Z - prev) ** 2).mean(1)
            sd = pd.DataFrame(Z).rolling(W, min_periods=5).std()
            clean[idx] = np.sqrt((sd ** 2).mean(1)).to_numpy()
            gaps = pd.Series(np.r_[np.nan, np.diff(t)])
            cad[idx] = (gaps.rolling(W, min_periods=5).std() / gaps.rolling(W, min_periods=5).mean()).to_numpy()
            ez_all[idx] = ez
            age[idx] = t - t[0]
        return age, clean, cad, ez_all, innov

    def _bin(self, age):
        return np.digitize(age, self.edges)

    def fit(self, feats, cohort_ids):
        """Learn the genuine same-age curves from a cohort of typical genuine TRAINING accounts."""
        f = feats[feats["client_id"].isin(set(cohort_ids))]
        age, clean, cad, ez, _ = self._raw(f)
        b = self._bin(age)
        rng = np.random.default_rng(self.seed)
        nb = len(self.edges) + 1
        self.m, self.s = np.zeros((nb, ez.shape[1])), np.ones((nb, ez.shape[1]))
        self.null = {k: [None] * nb for k in ("clean", "cad", "dev")}
        self.med = {k: np.ones(nb) for k in ("clean", "cad")}
        for k in range(nb):
            sel = b == k
            if sel.sum() < 30:
                continue
            self.m[k], self.s[k] = ez[sel].mean(0), ez[sel].std(0) + 1e-3
        dev = self._dev(ez, b)
        for k in range(nb):
            sel = np.where(b == k)[0]
            if len(sel) < 30:
                continue
            if len(sel) > self.null_cap:
                sel = rng.choice(sel, self.null_cap, replace=False)
            for name, arr in (("clean", clean), ("cad", cad), ("dev", dev)):
                v = arr[sel]
                v = np.sort(v[np.isfinite(v)])
                self.null[name][k] = v if len(v) >= 30 else None
                if name in self.med and self.null[name][k] is not None:
                    self.med[name][k] = float(np.median(v))
        self.fitted = True
        return self

    def _dev(self, ez, b):
        b = np.clip(b, 0, len(self.m) - 1)
        return np.sqrt((((ez - self.m[b]) / self.s[b]) ** 2).mean(1))

    def _rare(self, x, b, name, lower):
        out = np.zeros(len(x))
        for k in np.unique(b):
            v = self.null[name][min(k, len(self.edges))]
            sel = b == k
            if v is None:
                continue
            xs = x[sel]
            cnt = np.searchsorted(v, xs, side="right") if lower else len(v) - np.searchsorted(v, xs, side="left")
            p = (cnt + 1.0) / (len(v) + 1.0)
            out[sel] = np.where(np.isfinite(xs), -np.log(p), 0.0)
        return out

    def features(self, feats):
        if not self.fitted:
            raise ValueError("call fit() first")
        age, clean, cad, ez, innov = self._raw(feats)
        b = np.clip(self._bin(age), 0, len(self.edges))
        dev = self._dev(ez, b)
        vel = np.zeros(len(feats))
        cl = np.where(np.isfinite(clean), clean, np.nan)
        out = pd.DataFrame(index=feats.index)
        for _, idx in feats.groupby("client_id").indices.items():
            t, d = feats["t"].to_numpy()[idx], dev[idx]
            fast = slow = d[0]
            v = np.zeros(len(idx))
            for i in range(1, len(idx)):
                dt = max(t[i] - t[i - 1], 1e-4)
                fast += (1 - np.exp(-dt / 3.0)) * (d[i] - fast)
                slow += (1 - np.exp(-dt / 10.0)) * (d[i] - slow)
                v[i] = (fast - slow) / 7.0
            vel[idx] = v
        med_c, med_k = self.med["clean"][b], self.med["cad"][b]
        out["mat_dev"] = dev
        out["mat_vel"] = vel
        out["mat_clean"] = np.nan_to_num(np.log(np.maximum(cl, 1e-3) / med_c), nan=0.0)
        out["mat_cad"] = np.nan_to_num(np.log(np.maximum(cad, 1e-3) / med_k), nan=0.0)
        out["mat_rare_clean"] = self._rare(clean, b, "clean", lower=True)
        out["mat_rare_cad"] = self._rare(cad, b, "cad", lower=True)
        out["mat_rare_dev"] = self._rare(dev, b, "dev", lower=False)
        out["mat_rare_all"] = out["mat_rare_clean"] + out["mat_rare_cad"]
        out["mat_innov"] = innov
        return out


def infer_cultivation_start(t, innov, upto, min_seg=8):
    """Date the start of cultivation AFTER the fact: the single split of the history (up to ``upto``) where the
    noise variance drops most (Gaussian variance change-point). Returns the time of the first session after the split."""
    m = t <= upto
    t, x = t[m], np.maximum(innov[m], 1e-6)
    n = len(x)
    if n < 2 * min_seg + 2:
        return float(t[0]) if n else 0.0
    c1, _c2 = np.cumsum(x), np.cumsum(x ** 2)
    best, bk = -np.inf, min_seg
    for k in range(min_seg, n - min_seg):
        v1, v2 = c1[k - 1] / k, (c1[-1] - c1[k - 1]) / (n - k)
        if v2 >= v1:                                         # only a DROP in noise counts as cultivation
            continue
        ll = -0.5 * (k * np.log(v1) + (n - k) * np.log(v2))
        if ll > best:
            best, bk = ll, k
    return float(t[bk])
