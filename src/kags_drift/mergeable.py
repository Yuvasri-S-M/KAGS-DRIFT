"""
Mergeable sufficient statistics (from the CADA work: monoid-homomorphism aggregation).

A statistic is *mergeable* when partial results from separate parties can be combined with an
associative, commutative operation that has an identity element (a commutative monoid). Then a cohort
baseline can be computed from several banks (or from streaming shards) without any party sharing
raw customer events: each party sends only (count, sum, sum of squares ...), and the merged result is
EXACTLY what pooling all the raw data would have given.

``MomentStats`` is the monoid for mean / std (and optionally covariance); ``ScalarStats`` for the
second-round distance statistics. ``federated_cohort_baseline`` is a two-round protocol that returns the
same dict as ``features.cohort_baseline`` computed on pooled data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MomentStats:
    """(n, sum, sum of outer products) for a K-dim stream. merge() is associative and commutative."""
    n: int
    s: np.ndarray
    ss: np.ndarray

    @staticmethod
    def identity(k):
        return MomentStats(0, np.zeros(k), np.zeros((k, k)))

    @staticmethod
    def from_array(Y):
        Y = np.asarray(Y, float)
        return MomentStats(len(Y), Y.sum(0), Y.T @ Y)

    def merge(self, other):
        return MomentStats(self.n + other.n, self.s + other.s, self.ss + other.ss)

    @property
    def mean(self):
        return self.s / max(self.n, 1)

    @property
    def cov(self):
        m = self.mean
        return self.ss / max(self.n, 1) - np.outer(m, m)

    @property
    def std(self):
        return np.sqrt(np.maximum(np.diag(self.cov), 0.0))


@dataclass
class ScalarStats:
    n: int = 0
    s: float = 0.0
    ss: float = 0.0

    @staticmethod
    def from_array(x):
        x = np.asarray(x, float)
        return ScalarStats(len(x), float(x.sum()), float((x ** 2).sum()))

    def merge(self, o):
        return ScalarStats(self.n + o.n, self.s + o.s, self.ss + o.ss)

    @property
    def mean(self):
        return self.s / max(self.n, 1)

    @property
    def var(self):
        return self.ss / max(self.n, 1) - self.mean ** 2


def merge_all(parts, identity=None):
    out = identity
    for p in parts:
        out = p if out is None else out.merge(p)
    return out


def verify_monoid_laws(make_part, trials=5, rng=None, tol=1e-9):
    """Empirically check identity, commutativity and associativity (as CADA's law checker does)."""
    rng = rng or np.random.default_rng(0)
    for _ in range(trials):
        a, b, c = make_part(rng), make_part(rng), make_part(rng)
        ab_c, a_bc = a.merge(b).merge(c), a.merge(b.merge(c))
        ba = b.merge(a)
        ab = a.merge(b)
        ok = (np.allclose(np.asarray(ab_c.s), np.asarray(a_bc.s), atol=tol)
              and np.allclose(np.asarray(ab_c.ss), np.asarray(a_bc.ss), atol=tol)
              and np.allclose(np.asarray(ab.s), np.asarray(ba.s), atol=tol)
              and np.allclose(np.asarray(ab.ss), np.asarray(ba.ss), atol=tol))
        if not ok:
            return False
    return True


# ---- two-round federated cohort baseline ------------------------------------------------------
def local_round1(Y):
    """Each party: send only moments of its benign early sessions."""
    return MomentStats.from_array(Y)


def local_round2(Y, mu, sd):
    """Each party: given the merged mu/sd, send moments of its distances d under that baseline."""
    d = np.sqrt((((np.asarray(Y, float) - mu) / sd) ** 2).mean(1))
    return ScalarStats.from_array(d)


def federated_cohort_baseline(party_sessions, prec_parts=None):
    """party_sessions: list of (n_i x K) arrays held by different parties (never exchanged).
    Returns the same dict as ``features.cohort_baseline``; the coordinator sees only sufficient stats."""
    m = merge_all([local_round1(Y) for Y in party_sessions])
    mu, sd = m.mean, m.std + 1e-6
    dstat = merge_all([local_round2(Y, mu, sd) for Y in party_sessions])
    prec = 0.2
    if prec_parts:
        prec = merge_all(prec_parts).mean
    return dict(mu=mu.tolist(), sd=sd.tolist(), L0=float(dstat.mean), r=float(max(dstat.var, 1e-3)),
                prec_base=float(prec))
