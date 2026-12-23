"""
Optional v3 streaming features, built from the earlier NEHPFI and circulation work.

Both operate on the entity's standardized behavior vector Z (already computed by ClientState) and are
strictly causal, irregular-time, O(K^2) per event.

PHASE FIELD (from NEHPFI: hyperbolic phase-field + coherence + vortex)
  For each channel k the point (z_k, v_k) in the value-velocity plane is mapped into the Poincare disk
  (exponential map at the origin, curvature -1), giving a hyperbolic radius rho_k and a phase
  phi_k = atan2(v_k, z_k). Features: multi-scale mean radius, amplitude-weighted phase coherence across
  channels (order parameter), coherence of the two ACTION channels, and a winding/vortex measure
  (net phase rotation of the mean phasor, decayed). All also relative to the entity's own warm-up.

CIRCULATION (from the broken-detailed-balance detector)
  Exponentially-weighted antisymmetric lag-1 cross-covariance C_ij = E[z_i(k-1) z_j(k)] - E[z_j(k-1) z_i(k)]
  over successive sessions: zero when behavior is time-reversible, signed when one channel consistently
  LEADS another. It is measured against the entity's own warm-up pattern (a stable natural lead-lag is
  normal; a CHANGE in who leads whom is the signal) and scaled by its own sampling noise (effective sample
  size), so the features are z-scores. By construction it does not respond to a change in any single
  channel's mean or variance.
"""
from __future__ import annotations

import numpy as np

PHASE = ["ph_rho", "ph_rho_fast", "ph_coh", "ph_coh_act", "ph_wind", "ph_rho_rel", "ph_coh_rel"]
CIRC = ["circ_norm", "circ_rel", "circ_act", "circ_max"]
EXT_COLS = PHASE + CIRC


class ExtState:
    def __init__(self, n_dims, action_idx=(3, 4), tau_slow=3.0, tau_fast=1.0, tau_wind=5.0, tau_circ=12.0):
        self.K = n_dims
        self.act = [i for i in action_idx if i < n_dims][:2]
        self.tau = dict(slow=tau_slow, fast=tau_fast, wind=tau_wind, circ=tau_circ)
        self.ref = dict(rho=1.0, coh=0.5)          # defaults for cohort mode (no warm-up)
        self.C_ref = np.zeros((n_dims, n_dims))
        self.n_ref = np.inf                        # cohort mode: reference (zero lead-lag) is exact
        self._acc = []
        self.reset()

    def reset(self):
        self.zprev = None
        self.t_prev = None
        self.vs = np.ones(self.K)                   # running velocity scale per channel
        self.rho_s = self.rho_f = None
        self.coh = None
        self.cact = None
        self.wind = 0.0
        self.phase_mean_prev = None
        self.M = np.zeros((self.K, self.K))         # decayed sum of z_i(k-1) z_j(k)
        self.W = self.W2 = 0.0                      # decayed weight sums (effective sample size)

    def freeze_reference(self):
        """Called once after the warm-up replay: store the entity's own normal phase-field and circulation."""
        if self._acc:
            a = np.array(self._acc)
            self.ref = dict(rho=float(a[:, 0].mean()) + 1e-6, coh=float(a[:, 1].mean()) + 1e-6)
        self.C_ref, self.n_ref = self._C(), max(self._neff(), 1.0)
        self._acc = []

    def reanchor(self):
        """Analyst accepted the change: the current lead-lag pattern becomes the new normal."""
        M, W, W2 = self.M.copy(), self.W, self.W2
        self.reset()
        self.M, self.W, self.W2 = M, W, W2
        self.C_ref, self.n_ref = self._C(), max(self._neff(), 1.0)

    def update(self, t, Z, record=False):
        Z = np.asarray(Z, float)
        out = {}
        if self.zprev is None:
            self.zprev, self.t_prev = Z.copy(), t
            return self._features(None, None, None)
        dt = max(t - self.t_prev, 1e-3)
        dZ = Z - self.zprev
        v = dZ / np.sqrt(dt)                         # diffusive scaling: irregular sampling safe
        self.vs = 0.98 * self.vs + 0.02 * np.maximum(np.abs(v), 0.05)
        u = np.stack([0.5 * (Z + self.zprev), v / (self.vs * 1.25)], axis=1)   # (K, 2) tangent vectors
        rho = np.linalg.norm(u, axis=1)              # hyperbolic radius of exp-map point = |u|
        phi = np.arctan2(u[:, 1], u[:, 0])
        # circulation: decayed lag-1 cross-moment between successive sessions
        a = np.exp(-dt / self.tau["circ"])
        self.M = a * self.M + np.outer(self.zprev, Z)
        self.W = a * self.W + 1.0
        self.W2 = a * a * self.W2 + 1.0
        self.zprev, self.t_prev = Z.copy(), t
        return self._features(dt, rho, phi, record=record)

    def _C(self):
        if self.W <= 0:
            return np.zeros((self.K, self.K))
        M = self.M / self.W
        return M - M.T

    def _neff(self):
        return (self.W ** 2) / self.W2 if self.W2 > 0 else 0.0

    def _features(self, dt, rho, phi, record=False):
        if rho is None:
            return {c: 0.0 for c in EXT_COLS}
        w = rho / (rho.sum() + 1e-9)
        phasor = (w * np.exp(1j * phi)).sum()
        coh = float(abs(phasor))
        pm = float(np.angle(phasor))
        mr = float(rho.mean())
        a_s, a_f = np.exp(-dt / self.tau["slow"]), np.exp(-dt / self.tau["fast"])
        self.rho_s = mr if self.rho_s is None else a_s * self.rho_s + (1 - a_s) * mr
        self.rho_f = mr if self.rho_f is None else a_f * self.rho_f + (1 - a_f) * mr
        self.coh = coh if self.coh is None else a_s * self.coh + (1 - a_s) * coh
        if len(self.act) == 2:
            ca = float(abs(np.cos(phi[self.act[0]] - phi[self.act[1]])))
        else:
            ca = 0.0
        self.cact = ca if self.cact is None else a_s * self.cact + (1 - a_s) * ca
        if self.phase_mean_prev is not None:
            dphi = (pm - self.phase_mean_prev + np.pi) % (2 * np.pi) - np.pi
            aw = np.exp(-dt / self.tau["wind"])
            self.wind = aw * self.wind + dphi
        self.phase_mean_prev = pm
        if record:
            self._acc.append((self.rho_f, self.coh))
        iu = np.triu_indices(self.K, 1)
        neff = max(self._neff(), 1.0)
        D = (self._C() - self.C_ref)[iu]
        se = np.sqrt(1.0 / neff + (0.0 if np.isinf(self.n_ref) else 1.0 / self.n_ref))
        zc = D / se
        refn = float(np.sqrt((self.C_ref[iu] ** 2).sum()))
        act = float(abs(zc[self._pair_index(iu)])) if len(self.act) == 2 else 0.0
        return dict(ph_rho=float(self.rho_s), ph_rho_fast=float(self.rho_f), ph_coh=float(self.coh),
                    ph_coh_act=float(self.cact), ph_wind=float(abs(self.wind)),
                    ph_rho_rel=float(self.rho_f / self.ref["rho"]), ph_coh_rel=float(self.coh / self.ref["coh"]),
                    circ_norm=float(np.sqrt((zc ** 2).mean())) if len(zc) else 0.0,
                    circ_rel=float(np.sqrt((D ** 2).sum()) / (refn + 0.5)) if len(D) else 0.0,
                    circ_act=act, circ_max=float(np.abs(zc).max()) if len(zc) else 0.0)

    def _pair_index(self, iu):
        a, b = sorted(self.act)
        return int(np.where((iu[0] == a) & (iu[1] == b))[0][0])
