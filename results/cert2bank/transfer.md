# CERT→Bank Transfer Benchmark

Features: kinematic drift + circulation/phase-field + NEHPFI. Thresholds from each target's own normal data (5% of normal people).

| target | method | AUC | flagged insiders / total | flagged benign / total | detected in window |
|---|---|---|---|---|---|
| sim:retail | raw | 0.694 | 0/57 | 2/106 | 0 |
| sim:retail | adapt | 0.762 | 27/57 | 6/106 | 26 |
| sim:retail | own | 0.863 | 35/57 | 9/106 | 34 |
| sim:retail | ewma | 0.739 | 1/57 | 6/106 | 1 |
| sim:mule | raw | 0.570 | 0/51 | 5/112 | 0 |
| sim:mule | adapt | 0.713 | 18/51 | 8/112 | 18 |
| sim:mule | own | 0.816 | 18/51 | 8/112 | 18 |
| sim:mule | ewma | 0.612 | 3/51 | 6/112 | 3 |
| sim:pair | raw | 0.701 | 0/57 | 2/106 | 0 |
| sim:pair | adapt | 0.834 | 34/57 | 10/106 | 33 |
| sim:pair | own | 0.851 | 39/57 | 8/106 | 38 |
| sim:pair | ewma | 0.736 | 1/57 | 6/106 | 1 |

Reading it:
- **raw**: CERT-only model, no adaptation.
- **adapt**: CERT + target benign negatives (no target attack labels).
- **self**: adapted + self-training on target train rows (pseudo-labels).
- **own**: target trained on its own train split (upper bound).
- **ewma**: label-free distance baseline.

If **adapt/self** AUC is near **ewma**, the CERT model learned nothing the simple score didn't already know.