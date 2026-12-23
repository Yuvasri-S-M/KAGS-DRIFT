"""
NEHPFI-2 logic fused with KAGS per-entity drift.

KAGS (ClientState) turns each entity's raw behavior into z-scores against ITS OWN baseline, plus kinematics
(level, velocity, acceleration, drift energy, creep). NEHPFI adds a second, geometric view of the same
z-stream, taken from nehpfi2c.py:

  1. HYPERBOLIC FIELD   value z and diffusive velocity form a complex tangent vector, mapped into the Poincare
                        disk (exponential map). Radius ~ how extreme; angle ~ where the channel sits in its
                        value/velocity phase plane.
  2. MULTI-SCALE        phase-frequency remap at scales (1, 2, 4): sees fast spikes and slow drifts alike.
  3. REFERENCE WAVE     a population benign reference R (Frechet-mean approximation) fitted on NORMAL entities
                        only, with a self-trimming loop that drops the least typical entities before refitting.
                        Interference = squared geodesic distance of each channel's field point from R.
  4. PHASE COHERENCE    benign pairwise phase relations (mean offset mu, concentration kappa) are learned;
                        coherence loss = kappa-weighted deviation from them: "channels no longer move together
                        the way normal people's channels do".
  5. VORTEX             amplitude-gated net phase rotation over the last few sessions (sustained cycling).
  6. ZERO-DAY SCORE     label-free: robust z-score of the above against normal entities; the worst component.
  7. INTERFERENCE ENSEMBLE  combines a supervised probability and the zero-day probability as complex
                        amplitudes weighted by each branch's confidence (formula and [0,1] normalization from
                        nehpfi2c.py).

Everything is strictly causal per entity (a row only sees that entity's earlier rows) and vectorized, so it can
be recomputed per cross-validation fold with a reference fitted on that fold's training entities only.
The complex-valued neural network from nehpfi2c.py is NOT included: it needs PyTorch and has not been validated
here; see docs/NEHPFI.md.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

SCALES = (1.0, 2.0, 4.0)
TWO_PI = 2 * np.pi
KINDS = ("int", "intmax", "coh", "vort")
NH_COLS = [f"nh{o}_{k}" for o in range(len(SCALES)) for k in KINDS]
NH_ALL = NH_COLS + ["nh_zd", "nh_zd_p"]


def mad_scale(x):
    med = np.median(x, axis=0)
    mad = np.median(np.abs(x - med), axis=0)
    sd = x.std(0)
    return np.where(mad > 1e-9, 1.4826 * mad, np.where(sd > 1e-9, sd, 1.0))


def poincare_exp_map(z, eps=1e-6):
    mag = np.abs(z)
    return np.tanh(mag) * (z / np.where(mag > eps, mag, eps))


def poincare_distance(u, v, eps=1e-6):
    diff2 = np.abs(u - v) ** 2
    denom = np.maximum((1 - np.abs(u) ** 2) * (1 - np.abs(v) ** 2), eps)
    return np.arccosh(np.clip(1 + 2 * diff2 / denom, 1.0, None))


def poincare_mean(points):
    m = points.mean(0)
    n = np.abs(m)
    return m * np.where(n >= 1, 0.999 / np.maximum(n, 1e-9), 1.0)


def wrap(a):
    return np.angle(np.exp(1j * a))


def interference_ensemble(p_readout, conf_readout, p_zeroday, conf_zeroday):
    """Two probabilities as complex amplitudes with confidence-dependent phase; result in [0, 1]."""
    w = 1.0 / np.sqrt(2)
    th1, th2 = (np.pi / 2) * (1 - np.asarray(conf_readout)), (np.pi / 2) * (1 - np.asarray(conf_zeroday))
    p1, p2 = np.clip(p_readout, 1e-6, 1 - 1e-6), np.clip(p_zeroday, 1e-6, 1 - 1e-6)
    amp = w * np.sqrt(p1) * np.exp(1j * th1) + w * np.sqrt(p2) * np.exp(1j * th2)
    # |amp|^2 ranges over [0, (w1+w2)^2] = [0, 2]; divide by (w1+w2)^2. (nehpfi2c.py divides by 2*w*w == 1, which
    # leaves the range at [0, 2] and clips every value above 1: its comment and its code disagree.)
    return np.clip(np.abs(amp) ** 2 / ((w + w) ** 2), 0.0, 1.0)


def ensemble_score(p_sup, p_zeroday):
    """Interference ensemble of a supervised probability and the label-free zero-day probability, each branch's
    confidence being its distance from 0.5 (the convention used in detectors.py)."""
    p1, p2 = np.asarray(p_sup, float), np.asarray(p_zeroday, float)
    return interference_ensemble(p1, np.abs(2 * p1 - 1), p2, np.abs(2 * p2 - 1))


def ecdf_prob(reference, x):
    ref = np.sort(np.asarray(reference, float))
    return np.searchsorted(ref, np.asarray(x, float), side="right") / max(len(ref), 1)


def _ewm(x, ids_slices, alpha):
    """Causal per-entity EWMA over sessions (starts at the entity's first value)."""
    out = np.empty_like(x, dtype=float)
    for a, b in ids_slices:
        seg = x[a:b]
        out[a:b] = lfilter([alpha], [1, -(1 - alpha)], seg, axis=0, zi=(1 - alpha) * seg[:1])[0]
    return out


class NEHPFIRef:
    def __init__(self, scales=SCALES, gate_q=75, trim=0.93, adapt_iters=2, alpha=0.3, vort_win=7,
                 max_fit_rows=300_000, pair_chunk=40_000):
        self.scales, self.gate_q, self.trim, self.adapt_iters = tuple(scales), gate_q, trim, adapt_iters
        self.alpha, self.vort_win, self.max_fit_rows, self.pair_chunk = alpha, vort_win, max_fit_rows, pair_chunk

    # ------------------------------------------------------------------ raw value / velocity
    @staticmethod
    def _tangent(feats, z_cols, id_col):
        X = feats[z_cols].to_numpy(float)
        t = feats["t"].to_numpy(float)
        ids = feats[id_col].to_numpy() if id_col else np.zeros(len(feats), dtype=int)
        same = np.r_[False, ids[1:] == ids[:-1]]
        Xp, tp = np.vstack([X[:1], X[:-1]]), np.r_[t[:1], t[:-1]]
        dt = np.clip(t - tp, 0.05, None)
        V = np.where(same[:, None], (X - Xp) / np.sqrt(dt)[:, None], 0.0)
        return X, V, ids, same

    def _field(self, X, V, om):
        T = X / self.val_scale + 1j * (V / self.vel_scale)
        Z = poincare_exp_map(T)
        return np.abs(Z) * np.exp(1j * om * np.angle(Z))

    # ------------------------------------------------------------------ fit (benign entities only)
    def _refit(self, Xs, Vs):
        self.Rs, self.gates, self.mus, self.kappas = [], [], [], []
        for om in self.scales:
            F = self._field(Xs, Vs, om)
            phi = np.angle(F)
            c = np.exp(1j * (phi[:, self.pairs[:, 0]] - phi[:, self.pairs[:, 1]])).mean(0)
            self.Rs.append(poincare_mean(F))
            self.gates.append(np.percentile(np.abs(F), self.gate_q, axis=0))
            self.mus.append(np.angle(c))
            self.kappas.append(np.abs(c))

    def fit(self, feats, z_cols, id_col="client_id", benign_ids=None):
        self.z_cols, self.id_col = list(z_cols), id_col
        self.K = len(self.z_cols)
        self.pairs = np.array([(j, k) for j in range(self.K) for k in range(j + 1, self.K)]).reshape(-1, 2)
        X, V, ids, same = self._tangent(feats, self.z_cols, id_col)
        m = np.isin(ids, benign_ids) if benign_ids is not None else np.ones(len(X), bool)
        self.val_scale = mad_scale(X[m])
        self.vel_scale = mad_scale(V[m & same]) if (m & same).any() else np.ones(self.K)
        idx = np.where(m)[0]
        if len(idx) > self.max_fit_rows:
            idx = idx[:: int(np.ceil(len(idx) / self.max_fit_rows))]
        Xs, Vs, ids_s = X[idx], V[idx], ids[idx]
        self._refit(Xs, Vs)
        self.n_trimmed = 0
        if id_col is not None:
            for _ in range(self.adapt_iters):                  # self-trimming adaptive reference
                u, inv = np.unique(ids_s, return_inverse=True)
                if len(u) < 10:
                    break
                F0 = self._field(Xs, Vs, self.scales[0])
                s = np.zeros((len(u), self.K), complex)
                np.add.at(s, inv, F0)
                cents = s / (np.abs(s) + 1e-9)
                R0n = self.Rs[0] / (np.abs(self.Rs[0]) + 1e-9)
                align = (cents * R0n.conj()).sum(1).real / self.K
                keep_u = align >= np.percentile(align, (1 - self.trim) * 100)
                if keep_u.all() or keep_u.sum() < 5:
                    break
                self.n_trimmed += int((~keep_u).sum())
                sel = keep_u[inv]
                Xs, Vs, ids_s = Xs[sel], Vs[sel], ids_s[sel]
                self._refit(Xs, Vs)
        return self

    # ------------------------------------------------------------------ causal per-session features
    def _raw(self, feats):
        X, V, ids, same = self._tangent(feats, self.z_cols, self.id_col)
        N = len(X)
        bounds = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
        sl = list(zip(bounds[:-1], bounds[1:]))
        out = {}
        for o, om in enumerate(self.scales):
            F = self._field(X, V, om)
            A, phi = np.abs(F), np.angle(F)
            I = np.clip(poincare_distance(F, self.Rs[o][None, :]) ** 2, 0, 60)
            coh = np.empty(N)
            kap, mu = self.kappas[o], self.mus[o]
            ks = kap.sum() + 1e-9
            for a in range(0, N, self.pair_chunk):
                p = phi[a:a + self.pair_chunk]
                dphi = p[:, self.pairs[:, 0]] - p[:, self.pairs[:, 1]]
                coh[a:a + self.pair_chunk] = (kap * (1 - np.cos(dphi - mu))).sum(1) / ks
            phip, Ap = np.vstack([phi[:1], phi[:-1]]), np.vstack([A[:1], A[:-1]])
            gate = (A > self.gates[o]) & (Ap > self.gates[o]) & same[:, None]
            dp = wrap(phi - phip) * gate
            vort = np.empty(N)
            for a, b in sl:                                    # sum of the last vort_win sessions' rotations
                cs = np.cumsum(dp[a:b], axis=0)
                lag = np.vstack([np.zeros((self.vort_win, self.K)), cs])[: b - a]
                vort[a:b] = (np.abs(cs - lag) / TWO_PI).mean(1)
            smooth = _ewm(np.column_stack([I.mean(1), I.max(1), coh]), sl, self.alpha)
            out[f"nh{o}_int"], out[f"nh{o}_intmax"], out[f"nh{o}_coh"] = smooth.T
            out[f"nh{o}_vort"] = vort
        return out

    def _zd(self, raw):
        # per kind: mean over scales of the robust z; the zero-day score is the WORST kind (a coherence break
        # must not be averaged away by quiet distance terms)
        per_kind = []
        for k in KINDS:
            z = [np.clip((raw[f"nh{o}_{k}"] - self.cal_med[f"nh{o}_{k}"]) / self.cal_mad[f"nh{o}_{k}"], 0, 25)
                 for o in range(len(self.scales))]
            per_kind.append(np.mean(z, axis=0))
        return np.max(per_kind, axis=0)

    def fit_transform(self, feats, z_cols, id_col="client_id", benign_ids=None):
        import pandas as pd
        self.fit(feats, z_cols, id_col, benign_ids)
        raw = self._raw(feats)
        ids = feats[id_col].to_numpy() if id_col else np.zeros(len(feats), int)
        m = np.isin(ids, benign_ids) if benign_ids is not None else np.ones(len(ids), bool)
        self.cal_med = {c: float(np.median(raw[c][m])) for c in NH_COLS}
        self.cal_mad = {c: float(max(1.4826 * np.median(np.abs(raw[c][m] - self.cal_med[c])), 1e-6)) for c in NH_COLS}
        zd = self._zd(raw)
        self.zd_scale = 6.0
        raw["nh_zd"], raw["nh_zd_p"] = zd, self._zd_prob(zd)
        return pd.DataFrame(raw, index=feats.index)

    def transform(self, feats):
        import pandas as pd
        raw = self._raw(feats)
        zd = self._zd(raw)
        raw["nh_zd"], raw["nh_zd_p"] = zd, self._zd_prob(zd)
        return pd.DataFrame(raw, index=feats.index)

    def _zd_prob(self, zd):
        """Smooth monotone map to [0,1). (An ECDF saturates at exactly 1 for every extreme value, which makes
        every entity's maximum tie at 1 and kills the alarm threshold.)"""
        return 1.0 - np.exp(-np.asarray(zd) / self.zd_scale)
