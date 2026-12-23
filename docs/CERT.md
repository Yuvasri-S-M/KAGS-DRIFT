# Training on the CERT insider-threat dataset (is this person malicious?)

## The dataset
**CERT Insider Threat Test Dataset**, Carnegie Mellon University Software Engineering Institute (with ExactData),
DOI `10.1184/R1/12841247`, free from CMU KiltHub. It is a *simulated* company: employees whose logon, USB, file,
email and web activity is logged for about 17 months, with red-team "insider" scripts injected.

| Release | Notes |
|---|---|
| `r4.2` | 1,000 users, 70 insiders, the "dense" release. **Start here.** |
| `r6.2` | about 4,000 users, only 5 insiders, the "sparse" release; much larger |

Download the release archive (e.g. `r4.2.tar.bz2`) **and** the `answers` archive. Extract both (7-Zip: extract the
`.bz2`, then the `.tar`) under `D:\dataset`, for example:

```
D:\dataset\r4.2\logon.csv  device.csv  file.csv  email.csv  http.csv  (LDAP\, psychometric.csv are ignored)
D:\dataset\answers\insiders.csv        (or the per-insider detail files)
```

* The default data folder is `D:\dataset`; change it with `--data` or the environment variable `KAGS_CERT_DIR`.
* If several releases sit under the folder the program **stops and asks** for `--release r4.2` rather than mixing them.
* The answers file lists every release; rows are filtered to the chosen release.

## The data lake: bronze -> silver -> gold
Built under `D:\dataset\_lake\<release>\` (change with `--lake`):

| Layer | What it holds | Files |
|---|---|---|
| **Bronze** | the raw CSVs, exactly as downloaded and never modified; only inventoried (path, size, columns, missing columns) | `bronze\manifest.json` |
| **Silver** | cleaned, typed, slim *event* tables with derived flags; every dropped or repaired row is counted by reason | `silver\<source>\part-*.csv.gz`, `silver\cleaning_report.json` |
| **Gold** | one row per person per active day, ready for feature extraction; people table with insider labels and windows; quality checks | `gold\sessions`, `gold\user_day_raw`, `gold\clients.csv`, `gold\schema.json`, `gold\quality.json` |

**Cleaning rules (silver):** parse timestamps (two formats; unparsable rows dropped), drop dates outside
2000-01-01..2035-12-31 (change with `--date-min/--date-max`), drop blank user names, normalize user names
(`DTAA/abc0001 ` -> `ABC0001`), drop duplicate event ids inside each 2M-row chunk, drop logon/device events whose
activity is not logon/logoff or connect/disconnect, treat non-numeric email sizes as 0. Every count is in
`cleaning_report.json` and printed.

**Gold:** 25 channels per person-day (logons incl. after-hours, distinct PCs, first/last hour; USB; file copies by
type; email incl. external recipients, attachments, size; web incl. job, cloud-storage, leak, hacking-tool sites).
Counts are log-scaled. People with fewer than `--min-days` (45) active days are dropped. `quality.json` records NaN
and inf counts, time ordering, how many answers users matched the logs, malformed windows, and how many insiders
finish before their 30-day baseline warm-up ends (those cannot be detected by design).

```
kags-drift prepare                       # whole lake from D:\dataset (skips if gold exists)
kags-drift prepare --stage silver        # only (re)clean
kags-drift prepare --stage gold          # only (re)aggregate, uses existing silver
kags-drift prepare --max-rows 2000000    # quick trial on the first 2M rows of each log
kags-drift prepare --force               # rebuild everything
```
Storage is CSV.gz by default. `--format parquet` works if you `pip install pyarrow` (not covered by the author's tests).

## Train and evaluate
```
kags-drift cert                              # prepare if needed, 5-fold cross-validation by person, final model
kags-drift cert --extended                   # + circulation / phase-field features
kags-drift cert-score --model cert_out\models\cert_gbm.joblib
```
Each person is tested exactly once by a model that never saw them; the alert threshold is set on other normal
people (about 5% ever flagged). Outputs in `cert_out\`: `cert_report.md`, `cv_summary.csv`, `cv_user_results.csv`,
`cv_oof_predictions.csv` (honest per-person results), `user_risk.csv` (final model, in-sample ranked list),
`models\cert_gbm.joblib`.

## Cross-check against the program's synthetic data
```
kags-drift cert-xcheck                       # reads D:\dataset, generates synthetic CERT-format data itself
kags-drift cert-xcheck --syn-users 500 --syn-days 400 --skip-ref
```
The program writes a synthetic company in the same file format (`cert-sample` generator: person-to-person
differences, subtle insiders, decoys such as crunch time and USB backups), cleans it through the same lake, then:
1. trains on real CERT and tests on the synthetic data,
2. trains on the synthetic data and tests on real CERT,
3. reports in-domain cross-validation of each as the reference, and what an oracle re-calibrated threshold would give.

Output: `cert_xcheck_out\xcheck_report.md`, `xcheck_summary.csv`, per-person CSVs.

## Limits to state plainly
* **Not run on the real CERT files by the author of this code**; tested only on CERT-format stand-ins. The
  loader prints the first insiders it found; check those dates. If the answers layout differs, adjust
  `load_answers` in `cert_data.py`.
* **The synthetic data is written by this program.** Training on CERT and testing on it measures transfer to
  those attack styles, not truth about real insiders. CERT itself is simulated too.
* With 70 insiders, results have wide error bars; report the spread over folds.
* Psychometric scores and the LDAP org chart are not used. Day-level aggregation cannot see minute-level tricks.
* Detection inside the malicious window (and its delay) is reported; this is detection, not advance prediction.
