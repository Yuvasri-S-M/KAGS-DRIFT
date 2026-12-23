"""v8 evasion-resistance features: threshold hugging, channel agreement, path efficiency.

Everything here is computed from the per-session table that ``build_features`` already produces
(columns ``ewma_d``, ``t`` and ``z_<channel>``), strictly causally (a row only looks at the past),
so it can be used live exactly like the other features.

THRESHOLD HUGGING
  An attacker who knows (or guesses) the alarm level keeps the behaviour distance just UNDER it for days.
  A normal customer almost never sits for long in the narrow band just under the alarm level, and
  a life event or trip leaves it again after it settles. The features measure that:

  hug_band   share of the last ``win`` sessions spent in the band [benign 90th percentile, alarm level)
  hug_press  how close the recent average is to the alarm level (0 if the level was crossed: the normal detector owns that case)
  hug_flat   a high recent level that barely moves (plateau under a ceiling)
  hug_cusum  threshold-FREE evidence accumulator: sums up the small excess over a normal level, day by day,
             so staying under the line does not stop the evidence from building. This is the part that
             does not depend on knowing where the line is, which is the actual defence.
  hug_hold   days since the accumulator was last at zero (how long the pressure has been sustained)

CHANNEL AGREEMENT (per-channel smoothed drift ez)
  chan_conc    how concentrated the drift is in few channels (1 = one channel)
  chan_sign    do the channels move in the same direction (1 = all the same sign)
  chan_action  share of the drift sitting in the action channels (payee / amount ...)

PATH EFFICIENCY
  path_eff     net movement / distance travelled over the last ``path_win`` sessions in channel space:
               near 1 = a straight one-way push, near 0 = wandering around
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HUG = ["hug_band", "hug_press", "hug_flat", "hug_cusum", "hug_hold"]
CHAN = ["chan_conc", "chan_sign", "chan_action"]
PATH = ["path_eff"]
EVASION = HUG + CHAN + PATH


class EvasionModel:
    def __init__(self, dims, action_idx=(3, 4), win=12, path_win=15, tau_ez=5.0):
        self.dims = list(dims)
        self.action_idx = [i for i in action_idx if i < len(self.dims)]
        self.win, self.path_win, self.tau_ez = int(win), int(path_win), float(tau_ez)
        self.T = self.lo = self.mid = self.k = self.h = None

    def fit(self, feats, benign_ids):
        """Learn the alarm level of an EWMA detector and the normal level from benign TRAINING clients only."""
        b = feats[feats["client_id"].isin(set(benign_ids))]
        mx = b.groupby("client_id")["ewma_d"].max()
        self.T = float(np.quantile(mx, 0.95))                 # level an EWMA alarm at ~5 % false alarms would use
        self.lo = float(np.quantile(b["ewma_d"], 0.90))
        self.mid = float(np.quantile(b["ewma_d"], 0.75))
        if self.T <= self.lo:
            self.T = self.lo * 1.2
        gap = max(self.T - self.mid, 1e-3)
        self.k, self.h = 0.25 * gap, 5.0 * gap
        return self

    def features(self, feats):
        if self.T is None:
            raise ValueError("call fit() first")
        zc = ["z_" + d for d in self.dims]
        out = np.zeros((len(feats), len(EVASION)))
        W, PW = self.win, self.path_win
        for _, idx in feats.groupby("client_id").indices.items():
            g = feats.iloc[idx]
            ew, t = g["ewma_d"].to_numpy(), g["t"].to_numpy()
            n = len(ew)
            s = pd.Series(ew)
            inb = pd.Series(((ew >= self.lo) & (ew < self.T)).astype(float))
            band = inb.rolling(W, min_periods=1).mean().to_numpy()
            rmean = s.rolling(W, min_periods=1).mean().to_numpy()
            rstd = s.rolling(W, min_periods=2).std().fillna(0.0).to_numpy()
            rmax = s.rolling(W, min_periods=1).max().to_numpy()
            press = np.where(rmax < self.T, rmean / self.T, 0.0)
            flat = np.maximum(rmean - self.mid, 0.0) / (rstd + 0.05)
            cus, hold = np.zeros(n), np.zeros(n)
            acc, last0 = 0.0, t[0]
            for i in range(n):
                dt = t[i] - t[i - 1] if i else 0.0
                acc = max(0.0, acc + (ew[i] - self.mid - self.k) * dt)
                if acc == 0.0:
                    last0 = t[i]
                cus[i], hold[i] = acc / self.h, t[i] - last0
            Z = g[zc].to_numpy()
            ez, e = np.zeros_like(Z), np.zeros(Z.shape[1])
            for i in range(n):
                dt = t[i] - t[i - 1] if i else 1.0
                a = np.exp(-max(dt, 1e-4) / self.tau_ez)
                e = a * e + (1 - a) * Z[i]
                ez[i] = e
            e2 = ez ** 2
            tot = e2.sum(1) + 1e-9
            conc = ((e2 / tot[:, None]) ** 2).sum(1)
            sign = np.abs(ez.sum(1)) / (np.abs(ez).sum(1) + 1e-9)
            act = e2[:, self.action_idx].sum(1) / tot if self.action_idx else np.zeros(n)
            step = np.r_[0.0, np.sqrt((np.diff(ez, axis=0) ** 2).sum(1))]
            cum = np.cumsum(step)
            j = np.maximum(np.arange(n) - PW, 0)
            net = np.sqrt(((ez - ez[j]) ** 2).sum(1))
            path = cum - cum[j]
            eff = np.where(path > 0.05, net / (path + 1e-9), 0.0)
            out[idx] = np.column_stack([band, press, flat, cus, hold, conc, sign, act, eff])
        return pd.DataFrame(out, columns=EVASION, index=feats.index)
