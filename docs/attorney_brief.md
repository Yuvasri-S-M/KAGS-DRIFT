# Attorney brief (DRAFT - not legal advice, no prior-art search completed)

Generated 2026-10-18 by `kags-drift evidence` (3 seeds x 500 accounts per setting).
All numbers are on SIMULATED data written by the inventor. They show the method finds what the simulator generates;
they are not evidence on real data. Real or independent data is still required before any claim is relied on.

## 1. Technical problem
Fraudsters cultivate synthetic identities that look like normal customers for months, then bust out. Fixed thresholds and
single-account drift detectors miss them because the account has no genuine history to drift away from, and an attacker
can stay under any fixed alarm line.

## 2. What the data supports as the core (one sentence)
Detecting an account that matures unnaturally cleanly, by comparing its recent behavioural variability and its
session-timing regularity, at its current age, with an age-matched cohort of genuine accounts, and alerting when both are
rarer than a statistical criterion, before the account begins to bust out.

## 3. What the data does NOT support
- The originally proposed core (score dwelling just under the alarm threshold, with low variability) is implemented in
  `hugging.py` and was tested. It works in a clean unit test (a score held flat just under the line), but on the
  simulated attackers it detected 0/78 synthetic accounts in every setting and, as a retail hider detector, almost none
  (table 6). Genuine life events also dwell under the alarm line and set the threshold, so the dwell signal does not
  separate them. Do NOT make it a claim element on this evidence.
- Against the attacker that knows the too-clean statistic, the label-free statistic alone caught 0/78.
  The supervised model keeps a modest edge over the baseline that is not statistically separable (table 4).
- The benign-excursion atlas and the v8 hugging features add nothing measurable (table 5); drop them from the claims.

## 4. Measured effect: caught BEFORE the bust-out starts (pooled over seeds, Wilson 95% interval, false-alarm budget 5%)
| attacker | baseline | + maturation (core) | + atlas + maturation | threshold-proximity alone | verdict for the core vs baseline |
|---|---|---|---|---|---|
| mimic 0.5 | 61/78 (0.68-0.86) | 75/78 (0.89-0.99) | 76/78 (0.91-0.99) | 0/78 (0.00-0.05) | SUPPORTED (intervals do not overlap) |
| mimic 0.9 | 33/78 (0.32-0.53) | 44/78 (0.45-0.67) | 37/78 (0.37-0.58) | 0/78 (0.00-0.05) | SUGGESTIVE only (intervals overlap) |
| targeted (knows the statistic) | 27/78 (0.25-0.46) | 34/78 (0.33-0.55) | 36/78 (0.36-0.57) | 1/78 (0.00-0.07) | SUGGESTIVE only (intervals overlap) |

False-alarm rate of the core: 0.031 (baseline 0.057) at mimicry 0.5.
Thin-file customers are still flagged more often than typical customers by every detector; fairness is NOT solved.

## 5. Ablation at mimicry 0.5 (drop one part of the full model)
| variant | caught |
|---|---|
| full - rarity scores | 75/78 (0.89-0.99) |
| full - cleanliness | 76/78 (0.91-0.99) |
| full - session-timing regularity | 71/78 (0.83-0.96) |
| full - deviation/velocity | 75/78 (0.89-0.99) |
| full + v8 hugging features | 75/78 (0.89-0.99) |

## 6. Threshold-hugging statistic on the retail hiders
| detector | caught | false alarms |
|---|---|---|
| EWMA(distance) | 1/66 (0.00-0.08) | 0.049 |
| EWMA(distance): threshold-proximity statistic alone | 0/66 (0.00-0.06) | 0.038 |
| EWMA(distance) OR threshold-proximity | 0/66 (0.00-0.06) | 0.060 |
| GBM baseline | 62/66 (0.85-0.98) | 0.055 |
| GBM baseline: threshold-proximity statistic alone | 4/66 (0.02-0.15) | 0.104 |
| GBM baseline OR threshold-proximity | 58/66 (0.78-0.94) | 0.071 |

Full tables: `evidence_pooled.csv`, `evidence_by_seed.csv`.

## 7. Draft claim skeleton (for an attorney to rewrite)
Claim 1 (method): receiving a time series of behavioural measurements for an account; computing, over a trailing window,
(a) a variability measure and (b) a session-timing regularity measure; selecting a baseline from a cohort of genuine
accounts matched to the account's age; computing for each measure a rarity value relative to that baseline; generating
an alert when both rarity values exceed a criterion; and performing a technical action (raise the monitoring level,
lower transaction limits, require re-authentication).

| element | code | status in this study |
|---|---|---|
| age-matched cohort baseline | `maturation.py` `MaturationModel.fit` | SUPPORTED (intervals do not overlap) at mimicry 0.5 |
| variability + timing rarity | `maturation.py` `mat_rare_clean`, `mat_rare_cad` | label-free alone caught 50/78 at mimicry 0.5, 1/78 at 0.9, 0/78 vs the targeted attacker |
| harder attackers | `simulate.py` `mimic`, `target_stat` | core vs baseline: SUGGESTIVE only (intervals overlap) at mimicry 0.9; SUGGESTIVE only (intervals overlap) for the targeted attacker |
| persistence over N sessions | `persistence.py` | tested in `kags-drift synth`, not in this study |
| conformal p-values + online FDR | `persistence.py` | NOT SUPPORTED: no alarms at these sample sizes (see the LORD++ note printed by `novel`) |
| start of cultivation by variance change-point | `maturation.py` `infer_cultivation_start` | see `kags-drift synth` late-label table |
| days to bust-out predicted | `cashout.py` | see `kags-drift synth` timer table |
| threshold-proximity dwell statistic | `hugging.py` | NOT SUPPORTED (section 3) |
| benign-excursion survival model (atlas) | `atlas.py` | NOT SUPPORTED (table 5) |

## 8. Known overlap to review first
A US patent application (publication 20240232892, number 12632866) claims profiling new-account activity against customer,
peer-group and fraudster profiles with an ML score, alert and block. Vendor material already describes "too clean"
seasoning behaviour and lifecycle/maturation monitoring. The age-matched variability and timing rarity score, the
variance change-point dating of the start, and the thin-file fairness audit were not found in a quick search only; this
is not a completed prior-art search.

## 9. India Section 3(k) notes
Tie the claim to the technical action and to the technical effect (earlier detection at the same false-alarm rate);
avoid wording that reads as a pure mathematical method.

## 10. Before filing
Complete a real prior-art search; test on real or independent data; keep `lab_notebook.md` current; do not publish or
push to GitHub before at least a provisional filing.
