# v7: the ideas a prior-art review marked as open

A separate review (web search only, no patent claim text, not re-verified here) marked most ideas "crowded" and a
few as open or mostly open. Only those are built here; the crowded ones (regime switching, Wasserstein drift,
Koopman, neural ODEs, decoys, alert-queue RL, federated drift, ...) are deliberately left out. "Open" means nothing
close was found, not that nothing exists. Get a professional search before claiming novelty.

```
kags-drift novel --domain retail --clients 250 --seed 7            # simulator study (about 4 minutes)
kags-drift novel --cert-data D:\dataset\CERT                       # the applicable parts on real CERT
```
`novel_out\` receives `detection.csv`, `fairness_by_group.csv`, `fdr_study.csv`, `onset_inference.csv`,
`weak_labels.csv`, `early_warning.csv`.

## What was built, and what it measured
Retail simulator, 250 customers per seed, seeds 7/8/9, about 18 test attackers per seed, 5% per-person false-alarm
budget. Raw files: `results/v7_retail/`. Small test sets: differences of one or two attackers are noise.

| Idea (module) | Result over 3 seeds | Read it as |
|---|---|---|
| **Benign-drift atlas, overdue-to-settle** (`atlas.py`): survival curve of how long benign excursions last; alarm = how surprising an unsettled excursion's age is | Detection 0.61 vs baseline 0.67 (not better). Label-free alarm alone: 0.00 / 0.11 / 0.00 | **No detection gain** as an added feature. Kept as a measurement tool |
| **Persistence + atlas** (`persistence.py`) | Detection unchanged. Life-event false alarms 0.14 -> 0.00, 0.125 -> 0.125, 0.71 -> 0.43 | Possibly fewer genuine-drift false alarms; only 7-8 life-event customers per seed |
| **Conformal p-values valid under genuine drift** | Test benign alarm rate stayed below the budget (0.03 vs 0.05); validity checked in `tests/test_v7.py` | The guarantee is real by construction (calibration set includes genuine drift) |
| **Online FDR control, LORD++** | **Zero alerts in all 3 seeds** | At this scale the p-values are too coarse (about 1/(calibration size + 1)) and there are too few hypotheses. Needs a large normal population; CERT (about 900 normal users) is the realistic test. Control and power are checked on synthetic p-values in the tests |
| **Onset inference** (`onset.py`): change point of the distance series before an alert | Median onset error 5.7-8.5 days vs 10-18 days for "onset = alert time" in every seed | Consistent, useful for exposure estimates |
| **Training with delayed labels using inferred onsets** | Detection: naive window 0.43, inferred 0.58, true onsets 0.67 (inferred = 0.28/0.61 → 0.33/0.33 → 0.67/0.81 by seed) | Recovers about 60% of the loss from bad labels; no recovery in one seed |
| **Self-exciting precursors, Hawkes** (`hawkes.py`) | Early warning (alert in the 5 days before takeover): warned share higher in 2 of 3 seeds (0.32 vs 0.22; 0.41 vs 0.14), equal in the third | Suggestive. **The fit sits on the edge of the parameter grid** (branching 0.9) and the simulator's precursors are not truly self-exciting, so the model is misspecified; a better likelihood does not prove self-excitation (slow rate differences between accounts look like it) |
| **Fairness audit** (`novel.py`): false-alarm rate by life-event / travel group | Life-event customers are the group alarmed most (0.125-0.71), every seed, for every detector | The audit works and shows the disparity; none of the ideas fixes it reliably |

## Honest summary
Strongest: **onset inference** and **label repair**, then **Hawkes early warning** (suggestive). No detection gain
from the atlas or persistence. Online FDR is implemented and verified but powerless at simulator scale. Everything
is simulated; the CERT run (`--cert-data`) is where the real evidence will come from. Hawkes and fairness need
precursor signals and group labels, which CERT does not have, so they are simulator-only.
