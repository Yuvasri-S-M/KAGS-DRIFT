# Threshold hugging: an attacker who stays just under the alarm line

## Prior art (informal searches, not a patent search)
* The problem is well known. Control-systems security calls these **stealthy attacks**: the attacker keeps the detector's statistic
  below the threshold (Cardenas et al.; "worst possible undetected attack"). IT security writes about the "sub-threshold space".
* Known cures: **randomised / moving-target detector thresholds** (Giraldo, Cardenas and Sanfelice; Anand, Hassan and Sandberg 2025),
  **game-theoretic threshold choice** (attacker-defender games), and measuring the **impact** a stealthy attacker can still cause.
* Not found: using the evader's own **dwell just under the line** (and the shape of the drift) as a detection signal for per-entity
  behaviour drift, nor the cost-of-evasion measurement for per-customer drift. "Not found" is not proof it does not exist.
* Other ideas folded in as features only: **time-to-event** prediction is published (survival models for fraud and for CERT insiders);
  **cross-channel profiling** is heavily patented, and vendors say several sensitive changes at once RAISE compromise risk, so
  channel agreement is learned, not assumed; **path efficiency** is a simple formula, a feature not a claim.

## What is built
| Piece | File | Idea |
|---|---|---|
| Hugging signature | `hugging.py` (`HugBand`) | dwell in the band [0.75T, T), share of recent sessions in it, flatness, upward creep, and -log of the benign survival of such dwell times |
| Randomised threshold | `hugging.py` | alarm level T * exp(sigma * eps) with a secret per-session eps; T re-calibrated to the same benign false-alarm rate |
| Channel / path / direction | `channels.py` | breadth, sign agreement, concentration, net/path efficiency of the drift, cosine to learned attack and benign-excursion directions |
| Extra heads | `urgency.py` | days until cash-out (regressor) and attack-type classifier (abrupt / slow / adaptive) |
| Red team | `redteam.py` | an ORACLE evader tunes the displacement it keeps (gamma) until its score hugs 0.98 x the line; three rounds |

```
kags-drift hug --clients 300 --stage fit          # fits the pipeline (about 3 minutes)
kags-drift hug --clients 300 --stage redteam      # evader rounds; each round is cached, re-run if it times out
kags-drift cert --v8                              # the same feature groups inside the CERT cross-validation
```

## Result (retail simulator, 300 customers, 32 test attackers, 58 test normals, 18 evaders per round; results/v8_hug/)
| Detector | ordinary attackers: detected / false alarms | evaders hiding from stage 1: caught |
|---|---|---|
| stage 1: baseline behaviour drift | 0.59 / 0.00 | **0.00** (by construction) |
| + hug signature only | 0.59 / 0.03 | **0.33** |
| + channel / path / direction only | 0.72 / 0.02 | **0.33** |
| both (stage 2) | 0.69 / 0.03 | **0.39** |
| **control**: different features, no hug | 0.59 / 0.03 | **0.00** |
| baseline + randomised threshold | 0.25 / 0.05 | 0.00 |
| stage 2 + randomised threshold | 0.25 / 0.05 | 0.06 |

Evaders that then adapt to stage 2 hide again (caught 0.00) and keep 69% of their attack versus 77% against stage 1: hiding costs
only a little more. Extra heads: days-to-cash-out error 5.4 days against 8.8 for a constant guess (Spearman 0.80); attack type is
no better than always guessing the majority class.

## Reading it honestly
* Real: shape features (hug signature, path/direction) catch a third of attackers tuned to evade the baseline, where a control
  detector catches none, with false alarms still low.
* Not solved: an attacker who adapts to the new detector hides again. This is the usual result for any fixed detector.
* Randomised thresholds (as implemented, per-session noise) hurt ordinary detection and did not catch hiders here. Larger sigma or
  per-entity (not per-session) randomisation are untested. Randomising WHICH detector or feature subset is used is a next step.
* Simulated, behaviour channels only, small samples (18 evaders per round): differences of a few evaders are noise.
* False-alarm rates are measured on 58 normals and the threshold on about 40, so they wobble around the 5% budget.
