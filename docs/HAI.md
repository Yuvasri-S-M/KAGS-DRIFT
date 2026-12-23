# Testing on the HAI dataset (real data with labelled attacks)

HAI is recorded from an industrial control system test plant (not a bank). It is useful here because it has
real attacks with exact start and end times, so we can check how early drift detection notices an attack.

## What the command does
`kags-drift hai --data <folder>` reads `train*.csv` (normal) and `test*.csv` (attacks) from a folder such as
`hai-20.07`:
1. Learns what normal looks like for every sensor from the first train file.
2. Averages each 10-second window and combines the sensors of each subsystem (P1, P2, P3, P4) into one
   "how far from normal" number.
3. Runs the same drift engine as the bank demo (distance, velocity, acceleration, drift energy, ...).
4. Picks each detector's alarm threshold on the second train file so it raises about 2 false alarms a day.
5. Counts how many attack episodes in the test files each detector catches, and how many minutes it needs.

The attack labels are never used to set thresholds, only to score the result.

## Run it
```bat
kags-drift hai --data "C:\Users\aruna\Desktop\KAGS_Project\dataset\1\hai-20.07" --out hai_out
```
Useful options: `--alerts-per-day 5` (allow more false alarms), `--window 30` (30-second windows),
`--max-rows 200000` (read only part of each file, for a quick trial), `--grace-min 60`.
Results are written to `hai_out\`: `hai_summary.csv`, `hai_episodes.csv` and `hai_drift.png`.

## Reading the result
- `caught`: the detector raised an alarm while the attack was running.
- `median_delay_min`: minutes between the attack starting and the first alarm.
- `false_alerts_per_day_on_test`: alarms on test data away from attacks (the attack period and
  `--grace-min` minutes after it are left out).
- Detectors with a long memory (drift energy, baseline creep) stay high for hours after an attack, so they can
  show many false alarms on the test files even when they look fine on the normal file.

## Honest limits
- Only `hai-20.07` has been looked at. Other versions (21.03, 22.04, 23.05, haiend) use different column names;
  the reader is written to cope, but it has not been tried on them.
- The pipeline was tested on look-alike fake files, not on the real HAI files, so the first real run may need a fix.
- Combining sensors into 4 subsystem numbers throws information away, and the engine was designed for customer
  behaviour. A plain distance score may do as well as the drift scores here. Whatever the numbers say is the result.
