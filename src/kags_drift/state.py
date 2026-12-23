"""
Streaming (strictly causal) per-client drift state.

One ``ClientState`` per client. Feed sessions in time order with ``update(t, y)``:

* warm-up: the first ``base_days`` of sessions build the client's own baseline (mean/std);
  ``update`` returns ``None`` until the baseline is frozen
* afterwards each session returns a feature dict: distance, Kalman level / velocity /
  acceleration, drift energy, settling and reversion ratios, multi-channel breadth
* optional ``baseline`` (cohort mode) skips warm-up: used for brand-new accounts with no history
* optional per-session ``signals`` (failed logins, reset requests, support contacts) feed precursor features
* a *shadow* adaptive baseline absorbs slow change; its distance from the frozen anchor ("creep")
  exposes attackers who slowly retrain the profile, and ``reanchor()`` lets an analyst accept a
  genuine change

The same class is used to build training features in batch and to score live events, so there is
no train/serve skew. Time is in days (float). Irregular sampling is handled natively.
"""
from __future__ import annotations

import numpy as np

from .extended import CIRC, PHASE, ExtState

STATIC = ["d", "ewma_d", "breadth", "ez_max", "ez_action", "ezf_action", "breadth_fast"]
VELACC = ["V", "A", "Vz", "Az", "L_excess"]
EXTRA = ["E", "pos_run", "settle_ratio", "revert_ratio"]
FULL = STATIC + VELACC + EXTRA                       # legacy feature set (v0.1), kept unchanged
PRECURSOR = ["prec_ewma", "prec_ratio"]              # reconnaissance signals (failed logins, resets, contacts)
CREEP = ["creep", "creep_rate", "d_adapt"]           # slow baseline-poisoning guard
FULL_V2 = FULL + PRECURSOR + CREEP
FULL_V3 = FULL_V2 + PHASE + CIRC                     # v3: + phase-field (NEHPFI) + circulation features
NOSIG_V3 = FULL + CREEP + PHASE + CIRC               # v3 without precursor signals


class OutOfOrderError(ValueError):
    """Event timestamp is earlier than the client's previous event."""


class InvalidEventError(ValueError):
    """Event has the wrong shape or non-finite values."""


def kalman_step(x, P, dt, z, r, q):
    """One predict+update of a constant-acceleration Kalman filter (white-jerk process noise)."""
    F = np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    Q = q * np.array([[dt**5 / 20, dt**4 / 8, dt**3 / 6],
                      [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                      [dt**3 / 6, dt**2 / 2, dt]])
    x = F @ x
    P = F @ P @ F.T + Q
    K = P[:, 0] / (P[0, 0] + r)
    x = x + K * (z - x[0])
    P = P - np.outer(K, P[0, :])
    return x, P


class ClientState:
    def __init__(self, dims, action_idx=(3, 4), base_days=30.0, min_baseline=10, q=3e-4,
                 tau_ewma=3.0, tau_dim=5.0, tau_fast=1.0, tau_E=14.0, tau_pk=10.0,
                 baseline=None, n_signals=3, tau_prec=2.0, tau_shadow=15.0, tau_creep=5.0,
                 ext=False, robust_baseline=False, trim=0.93, trim_iters=2, tau_circ=12.0, hawkes=None,
                 sd_prior=None, prior_n=10.0):
        self.dims = list(dims)
        self.n_dims = len(self.dims)
        self.action_idx = [i for i in action_idx if i < self.n_dims]
        self.base_days, self.min_baseline, self.q = base_days, min_baseline, q
        self.tau = dict(ewma=tau_ewma, dim=tau_dim, fast=tau_fast, E=tau_E, pk=tau_pk,
                        prec=tau_prec, shadow=tau_shadow, creep=tau_creep)
        self.n_signals = n_signals
        self.sd_prior = None if sd_prior is None else np.asarray(sd_prior, float)
        self.prior_n = float(prior_n)
        self.hawkes = hawkes                            # {"beta": decay per day, "nbr": branching ratio} or None
        self.hk_S, self.hk_mu = 0.0, 0.0
        self.robust_baseline, self.trim, self.trim_iters = robust_baseline, trim, trim_iters
        self._ext = ExtState(self.n_dims, tuple(self.action_idx) or (0, 1), tau_circ=tau_circ) if ext else None
        self._replaying = False
        self.t_first = self.t_last = None
        self.frozen = False
        self._buf_t, self._buf_y, self._buf_s = [], [], []
        self.mu = self.sd = None
        self.L0 = self.r = None
        self.prec_base = 0.0
        self.x = self.P = self.t_prev = None
        self.n_scored = 0
        self.n_reanchors = 0
        if baseline is not None:                      # cohort mode: no warm-up
            self.mu = np.asarray(baseline["mu"], float)
            self.sd = np.asarray(baseline["sd"], float)
            self.L0, self.r = float(baseline["L0"]), float(baseline["r"])
            self.prec_base = float(baseline.get("prec_base", 0.0))
            self.hk_mu = self.prec_base
            self.frozen = True

    # ------------------------------------------------------------------ public API
    def update(self, t, y, signals=None):
        t = float(t)
        y = np.asarray(y, dtype=float)
        if y.shape != (self.n_dims,):
            raise InvalidEventError(f"expected {self.n_dims} features, got shape {y.shape}")
        sig = 0.0
        if signals is not None:
            sg = np.asarray(signals, dtype=float)
            if sg.shape != (self.n_signals,) or not np.all(np.isfinite(sg)) or np.any(sg < 0):
                raise InvalidEventError(f"signals must be {self.n_signals} non-negative finite counts")
            sig = float(sg.sum())
        if not (np.isfinite(t) and np.all(np.isfinite(y))):
            raise InvalidEventError("timestamp and features must be finite")
        if self.t_last is not None and t < self.t_last:
            raise OutOfOrderError(f"timestamp {t} is earlier than previous event {self.t_last}")
        self.t_last = t
        if self.t_first is None:
            self.t_first = t
        if not self.frozen:
            if t - self.t_first >= self.base_days and len(self._buf_t) >= self.min_baseline:
                self._freeze()
            else:
                self._buf_t.append(t)
                self._buf_y.append(y)
                self._buf_s.append(sig)
                return None
        return self._step(t, y, sig)

    @property
    def warming_up(self):
        return not self.frozen

    def summary(self):
        return dict(frozen=self.frozen, first_event_day=self.t_first, last_event_day=self.t_last,
                    sessions_scored=self.n_scored, reanchors=self.n_reanchors,
                    baseline_sessions=len(self._buf_t) if not self.frozen else None,
                    baseline_level=self.L0)

    # ------------------------------------------------------------------ internals
    def _spread(self, Y):
        """Per-channel baseline spread. With a cohort prior (``sd_prior``) the person's own variance is shrunk toward
        the cohort's typical within-person variance, sd^2 = (n*s^2 + k*prior^2)/(n + k), so a channel that was
        constant during warm-up (zero variance) cannot turn one later event into a z-score of ~1e6."""
        sd = Y.std(0)
        if self.sd_prior is not None:
            n = len(Y)
            sd = np.sqrt((n * sd ** 2 + self.prior_n * self.sd_prior ** 2) / (n + self.prior_n))
        return sd + 1e-6

    def _freeze(self):
        Y = np.array(self._buf_y)
        self.mu, self.sd = Y.mean(0), self._spread(Y)
        if self.robust_baseline:                      # self-trimming baseline (from NEHPFI-2b): drop the
            for _ in range(self.trim_iters):          # least typical sessions and refit, so an attacker already
                dd = np.sqrt((((Y - self.mu) / self.sd) ** 2).mean(1))   # present in the warm-up cannot define "normal"
                keep = dd <= np.quantile(dd, self.trim)
                if keep.sum() < self.min_baseline:
                    break
                self.mu, self.sd = Y[keep].mean(0), self._spread(Y[keep])
        d = np.sqrt((((Y - self.mu) / self.sd) ** 2).mean(1))
        self.L0, self.r = float(d.mean()), float(max(d.var(), 1e-3))
        self.prec_base = float(np.mean(self._buf_s)) if self._buf_s else 0.0
        span = (self._buf_t[-1] - self._buf_t[0]) if self._buf_t else 1.0
        self.hk_mu = float(np.sum(self._buf_s)) / max(span, 1.0) if self._buf_s else 0.0   # precursor events per day
        self.hk_S = 0.0
        self.frozen = True
        self._replaying = True
        for ti, yi, si in zip(self._buf_t, self._buf_y, self._buf_s):   # replay so the filter starts converged
            self._step(ti, yi, si, count=False)
        self._replaying = False
        if self._ext is not None:
            self._ext.freeze_reference()
        self._buf_t, self._buf_y, self._buf_s = [], [], []

    def reanchor(self):
        """Analyst confirmed the recent change is genuine: move the anchor baseline to where the client
        now is (recent mean) and reset all drift state, so a settled life event stops alerting."""
        if not self.frozen or self.x is None:
            raise ValueError("nothing to re-anchor yet (entity is still warming up)")
        self.mu = self.mu + self.sd * self.ez
        self._reset_dynamics(self.t_prev if self.t_prev is not None else 0.0)
        if self._ext is not None:
            self._ext.reanchor()
        self.n_reanchors += 1

    def _reset_dynamics(self, t):
        self.x = np.array([self.L0, 0.0, 0.0])
        self.P = np.diag([self.r, 1.0, 1.0])
        self.t_prev = t
        self.ewma = self.L0
        self.ez = np.zeros(self.n_dims)
        self.ezf = np.zeros(self.n_dims)
        self.ms = np.zeros(self.n_dims)
        self.E, self.run = 0.0, 0.0
        self.pkv, self.pkl = 0.0, self.L0
        self.creep_prev, self.creep_rate = 0.0, 0.0

    def _step(self, t, y, sig=0.0, count=True):
        Z = (y - self.mu) / self.sd
        d = float(np.sqrt((Z ** 2).mean()))
        if self.x is None:
            self.x = np.array([d, 0.0, 0.0])
            self.P = np.diag([self.r, 1.0, 1.0])
            self.ewma = d
            self.ez = np.zeros(self.n_dims)
            self.ezf = np.zeros(self.n_dims)
            self.ms = np.zeros(self.n_dims)
            self.E, self.run = 0.0, 0.0
            self.pkv, self.pkl = 0.0, max(self.L0, d)
            self.prec = sig
            self.hk_S = float(sig)
            self.creep_prev, self.creep_rate = 0.0, 0.0
        else:
            dt = max(t - self.t_prev, 1e-4)
            self.x, self.P = kalman_step(self.x, self.P, dt, d, self.r, self.q)
            a = np.exp(-dt / self.tau["ewma"])
            self.ewma = a * self.ewma + (1 - a) * d
            b = np.exp(-dt / self.tau["dim"])
            self.ez = b * self.ez + (1 - b) * Z
            bf = np.exp(-dt / self.tau["fast"])
            self.ezf = bf * self.ezf + (1 - bf) * Z
            L, V = self.x[0], self.x[1]
            self.E = self.E * np.exp(-dt / self.tau["E"]) + max(L - self.L0, 0.0) * dt
            vz = V / np.sqrt(max(self.P[1, 1], 1e-12))
            self.run = self.run + dt if vz > 0.5 else 0.0
            self.pkv = max(self.pkv * np.exp(-dt / self.tau["pk"]), abs(V))
            self.pkl = max(self.pkl * np.exp(-dt / self.tau["pk"]), L)
            ap = np.exp(-dt / self.tau["prec"])
            self.prec = ap * self.prec + (1 - ap) * sig
            if self.hawkes:
                self.hk_S = float(np.exp(-self.hawkes["beta"] * dt) * self.hk_S + sig)
            if abs(vz) < 1.0:                      # shadow baseline only absorbs non-accelerating change
                self.ms = self.ms + (1 - np.exp(-dt / self.tau["shadow"])) * (Z - self.ms)
            cr = float(np.sqrt((self.ms ** 2).mean()))
            bc = np.exp(-dt / self.tau["creep"])
            self.creep_rate = bc * self.creep_rate + (1 - bc) * (cr - self.creep_prev) / max(dt, 0.05)
            self.creep_prev = cr
        self.t_prev = t
        L, V, A = self.x
        sdV = np.sqrt(max(self.P[1, 1], 1e-12))
        sdA = np.sqrt(max(self.P[2, 2], 1e-12))
        act = self.action_idx
        feats = {
            "d": d, "ewma_d": float(self.ewma),
            "breadth": int((np.abs(self.ez) > 1.0).sum()), "ez_max": float(np.abs(self.ez).max()),
            "ez_action": float(np.abs(self.ez[act]).max()) if act else 0.0,
            "ezf_action": float(np.abs(self.ezf[act]).max()) if act else 0.0,
            "breadth_fast": int((np.abs(self.ezf) > 1.0).sum()),
            "L": float(L), "V": float(V), "A": float(A), "Vz": float(V / sdV), "Az": float(A / sdA),
            "L_excess": float(L - self.L0),
            "E": float(self.E), "pos_run": float(self.run),
            "settle_ratio": float(abs(V) / (self.pkv + 1e-3)),
            "revert_ratio": float(L / (self.pkl + 1e-3)),
            "L0": self.L0,
            "prec_ewma": float(self.prec),
            "prec_ratio": float(self.prec / (self.prec_base + 0.05)),
            "creep": float(np.sqrt((self.ms ** 2).mean())),
            "creep_rate": float(self.creep_rate),
            "d_adapt": float(np.sqrt(((Z - self.ms) ** 2).mean())),
        }
        for k, name in enumerate(self.dims):
            feats["z_" + name] = float(Z[k])
        if self.hawkes:                               # self-exciting precursor intensity (see hawkes.py)
            lam_ex = self.hawkes["nbr"] * self.hawkes["beta"] * self.hk_S
            feats.update(hk_S=float(self.hk_S), hk_lam_ratio=float((self.hk_mu + lam_ex) / (self.hk_mu + 0.02)),
                         hk_burst=float(lam_ex / (self.hk_mu + lam_ex + 1e-9)))
        if self._ext is not None:
            feats.update(self._ext.update(t, Z, record=self._replaying))
        if count:
            self.n_scored += 1
        return feats
