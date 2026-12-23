# Training across datasets: leave-one-dataset-out (LODO)

kags-drift's per-entity features are scalar summaries (distance, velocity, acceleration, drift energy, creep,
optionally circulation / phase-field / NEHPFI scores), so they do not depend on how many channels an entity has.
That lets ONE gradient-boosting drift head be trained on pooled rows from different worlds and tested on one it
never saw. HAI is one plant stream, not many people, so it is handled as a stream: its drift engine counts time
in windows (like ~1 session per day elsewhere) so features are comparable, and real minutes are kept for
false-alarms-per-day accounting. Thresholds always come from the TARGET's own normal data.

```
kags-drift bench --cert-data D:\dataset\CERT --hai-data D:\dataset\HAI\hai-22.04 --sim retail,mule,pair3
kags-drift bench --cert-data SAMPLE --sim retail,mule --nehpfi --ext        # stand-ins only, quick
```
Output: `bench_out\bench_report.md` and `bench_summary.csv`. For each target: transfer result, the result when trained
on its own data, and a label-free EWMA(distance) reference. **If transfer does not beat the label-free reference,
the pooled model learned nothing the simple score did not know.**

## What the stand-ins showed (3 simulators, a CERT-format stand-in, a fake HAI; NOT real data)
| target | transfer AUC | own-data AUC | label-free EWMA AUC |
|---|---|---|---|
| simulated retail | 0.847 | 0.827 | 0.761 |
| simulated mule | 0.785 | 0.940 | 0.732 |
| simulated approver pairs (pair3) | 0.689 | 0.645 | 0.581 |
| CERT-format stand-in (5 test insiders) | 0.600 | 0.950 | 0.925 |
| fake HAI (2 episodes) | caught 0 / 2 | n/a | caught 2 / 2 |

Between the simulated bank worlds, transfer beats the label-free reference. To the CERT stand-in and the fake HAI
it does not: a head trained elsewhere ranked them worse than plain distance. Test sets are tiny here, so treat this as
"the machinery works and transfer is NOT automatic", and let the real runs decide. A first version that mixed
time units (HAI minutes vs days elsewhere) transferred worse still; aligning the time scale was needed.
