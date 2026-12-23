# Patent claim plan for kags-drift (DRAFT for an attorney - not legal advice)

Date: 2026-10-18. Everything here is based on simulated data written by the inventor and on a quick (not
complete) web search. Nothing here is a finding of novelty or patentability.

## 1. What changed from the first plan

The first plan made "threshold hugging" the core. The v10 evidence run says the data does not support that:

| idea | result in `kags-drift evidence` | decision |
|---|---|---|
| Threshold-proximity dwell statistic (`hugging.py`, `ThresholdProximity`) | 0/78 synthetic accounts, about 0/66 retail hiders | Do NOT use as a claim element. Keep as an experimental feature. |
| Benign-excursion atlas (`atlas.py`) | no measurable gain | Drop from the claims. |
| Hawkes precursors | no gain at 1200 clients | Drop from the claims. |
| Age-matched cohort "too clean" rarity (`maturation.py`) | 75/78 vs 61/78 baseline at mimicry 0.5 (intervals do not overlap) | Make this the core. |

So the claim set below is built around the cohort-maturation idea, because that is the part the data supports.

## 2. What the quick prior-art search found (not a complete search)

- Peer-group analysis for card fraud is published (Weston, Hand, Whitrow et al.): accounts are compared with a
  group of similar accounts and flagged when they deviate. Application fraud on new accounts is discussed there.
  So "compare an account with similar accounts" is NOT new by itself.
- Vendor and consultancy material already says synthetic identities look "too clean" or "too consistent"
  (for example McKinsey and a 2026 industry framework page), and that peer comparison flags bust-out accounts.
- Recent synthetic-identity patents found (for example US 12,079,369 and US 12,111,920) concentrate on identity
  data, account counts and statuses, and links between identities, not on behavioural variability against an
  age-matched genuine cohort.
- A US application (publication 20240232892) already profiles new-account activity against peer groups.

What I did NOT find in this quick search: a lower-tail rarity test of BOTH behavioural variability AND
session-timing regularity against a genuine cohort matched on account age, a variance change-point to date the
start of cultivation after the bust-out is confirmed, or a days-to-bust-out timer built on them. Absence in a
quick search is not proof of novelty. A professional search must check these.

## 3. Revised claim skeleton

**Independent claim 1 (method), narrowed to what is specific:**
A computer-implemented method comprising: receiving per-session behavioural measurements of a newly opened
account; computing, over a trailing window, (a) a variability measure across the measurements and (b) a
session-timing regularity measure; selecting a reference distribution of the same two measures from genuine
accounts at the same account age; computing for each measure a lower-tail rarity value, being the share of the
genuine same-age accounts that are at least as variable and as irregular as the account; generating an alert when
both rarity values pass a criterion set from a false-alarm budget on held-out genuine accounts; and performing a
technical action on the account (raising monitoring, lowering transaction limits, or requiring re-authentication)
before the account begins its bust-out.

**Why "both measures" matters:** the ablation shows removing session-timing regularity cost the most (76 to 71 of 78),
so it is the better distinguishing element. Check that with an attorney and with more data.

**Dependent claims (one feature each, and only those with some support):**
1. Persistence: alert only if the criterion holds for N consecutive sessions (`persistence.py`).
2. Late-label repair: after a bust-out is confirmed, estimate the start of cultivation as the variance
   change-point and use that date to relabel earlier sessions for training (`maturation.py`
   `infer_cultivation_start`). Result: naive labels caught 73%, inferred start 98%, oracle 100% at mimicry 0.5.
3. Timer: predict the days left before the bust-out from the same features (`cashout.py`). Result: mean error
   17 days against 40 for guessing.
4. Fusing the rarity values with a supervised score by a monotone model that can only raise risk.
5. A fairness audit step that reports false-alarm rates for genuine thin-file customers separately.

**System and medium claims:** a processor and memory configured to run claim 1, and a non-transitory medium.

**Do not claim yet:** threshold-proximity dwell, atlas, Hawkes, conformal p-values with LORD++ (no alarms at these
sample sizes).

## 4. Where the claim is still weak (be honest with the attorney)

- Against skilled fakes the core is only SUGGESTIVE: 44/78 vs 33/78 at mimicry 0.9 and 34/78 vs 27/78 against the
  attacker that knows the statistic, with overlapping intervals.
- The label-free statistic alone caught 0/78 against the targeted attacker.
- Thin-file customers are still flagged 3 to 15 times more often than typical customers. Fairness is not solved.
- Simulator and attacker were written by the same person. This shows the method finds what the simulator
  generates, not that it works on real accounts.
- Section 3(k) (India) and Section 101 (US) risk: argue the technical action and the measured earlier detection at
  the same false-alarm rate.

## 5. Work plan before filing

1. **Independent data.** Find any real or third-party new-account data, even anonymised. Failing that, a different
   simulator written by someone else. This matters more than any new feature.
2. **Fix the thin-file false alarms.** Try conditioning the cohort on a thin-file indicator or on the first-day
   volume and test whether false alarms drop without losing detection.
3. **Run `kags-drift evidence` with more seeds** (for example 7,11,13,17,19,23) so the mimicry 0.9 and targeted
   intervals tighten. Do not change any code between looking at results and running the final study.
4. **Explain the CERT result** where static beat drift (send `cert_out\cv_user_results.csv`).
5. **Professional prior-art search** on the exact claim 1 wording and the two dependent claims 2 and 3.
6. **Keep `lab_notebook.md` current** with who decided what and when.
7. **Do not publish or push to GitHub** before at least a provisional filing.
