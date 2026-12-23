# NEHPFI x KAGS

KAGS gives every entity (person, account, approver pair, plant stream) a kinematic view of its own behavior:
distance from its own baseline, velocity, acceleration, drift energy, baseline creep. NEHPFI (from `nehpfi2c.py`)
adds a geometric view of the same standardized stream. `nehpfi.py` implements it per entity, strictly causal,
fitted only on TRAIN-split normal entities (refit per cross-validation fold).

| NEHPFI idea | Here |
|---|---|
| value + velocity -> complex tangent -> Poincare disk, at scales 1, 2, 4 | `NEHPFIRef._field` |
| reference wave (Frechet-mean approximation) with self-trimming refit | `fit`, `adapt_iters`, `trim` |
| interference = squared geodesic distance to the reference | `nh*_int`, `nh*_intmax` |
| pairwise phase coherence (benign offsets mu, concentration kappa) | `nh*_coh` |
| gated vortex / winding | `nh*_vort` |
| label-free zero-day score (worst robust-z component) | `nh_zd`, `nh_zd_p` |
| interference-weighted ensemble of supervised + zero-day | `ensemble_score` |

Deviations from `nehpfi2c.py`, on purpose:
* The interference ensemble is normalized by (w1+w2)^2 = 2 so it stays in [0, 1]; the original divides by
  2*w^2 = 1, which leaves values up to 2 that then get clipped.
* The complex-valued neural network and its auxiliary loss are **not** included (PyTorch, not validated here).
* NEHPFI features are computed in batch, so a model trained with them can be scored with `cert-score` but
  not by the live event-by-event API (the engine refuses it with a clear message).

## Use
```
kags-drift cert --nehpfi                  # CERT cross-validation with NEHPFI detectors + ablations
kags-drift cert --nehpfi --extended       # + circulation / phase-field
kags-drift evaluate --domain pair3 --nehpfi --ext
```
The CERT report adds: NEHPFI zero-day (label-free), GBM + NEHPFI, the interference ensemble, and the plain mean
and plain max of the same two branches. **Always read the last three together:** the interference formula only
earns a place if it beats the plain mean/max.

## What the stand-in showed (not evidence about real CERT)
On a CERT-format stand-in (120 users): the label-free NEHPFI zero-day scored AUC 1.000 against 0.72-0.86 for the
other label-free detectors, while the interference ensemble (0.998) was no better than the plain mean or max
(1.000). The stand-in is easy, so scores saturate; the real CERT run decides.
