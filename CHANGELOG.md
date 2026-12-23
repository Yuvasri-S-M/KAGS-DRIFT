# Changelog

## 0.10.0
- Merged v9/v10: cohort maturation model, cash-out timer, evasion features, synthetic-identity study, evidence study (`kags-drift synth`, `kags-drift evidence`).
- `hugging.py` keeps `HUG`/`HugBand` and gains `ThresholdProximity` (experimental; not supported by the evidence run).
- docs/PATENT_CLAIMS.md: claim plan aligned with the measured evidence.

## 0.8.0
- `hugging.py` (sub-threshold dwell signature, randomised threshold), `channels.py` (channel agreement, path efficiency, drift
  direction), `urgency.py` (days-to-cash-out and attack-type heads), `redteam.py` (oracle evader study with a control detector)
- `kags-drift hug`; `kags-drift cert --v8`; `simulate_client(delta_scale=...)` (default 1.0, behaviour unchanged)
- docs/HUGGING.md, results/v8_hug/

## 0.7.2
- Merges the separate 4-file patch (`onset.py`, `novel.py`, `persistence.py`, `detectors.py`) into v7.1: `novel` now says when LORD++
  cannot alarm because the calibration set is too small (a size limit, not a result). Apply THIS patch instead of both earlier ones.

## 0.7.1 (fixes)
- BUG: per-person baseline spread was `std + 1e-6`; a channel that was constant during warm-up turned one later event into a
  z-score of ~1e6 and swamped distance/velocity/energy. Now shrunk toward the cohort's within-person spread
  (`sd_prior`, default ON for CERT, `--no-shrink` to compare). Label-free distance AUC on a sparse-channel stand-in: 0.82 -> 1.00
- BUG: `novel` reused a feature cache from a different dataset (KeyError on CERT after a simulator run); cache is now keyed by the data
- BUG: `evaluate` / `onset_study` crashed when a person had no monitored days; such people now simply never alarm
- Hour channels on days with no logon are filled with the person's own typical hour (was a fixed 9:00 / 17:00); gold pipeline v3,
  stale gold is rebuilt from silver automatically
- CERT cross-validation adds persistence (m=3) variants of the main detectors

## 0.7.0
- `atlas.py` (benign-drift atlas, overdue-to-settle), `persistence.py` (persistence statistic, conformal p-values, LORD++),
  `onset.py` (onset inference, weak-label experiment), `hawkes.py` (self-exciting precursor features, opt-in), `novel.py`
- `kags-drift novel`; results in results/v7_retail/; docs/NOVEL_V7.md

## 0.6.0
- `--nehpfi` for `cert` / `cert-xcheck`: NEHPFI x KAGS in the CERT cross-validation (reference fitted per fold on training
  normals), saved model with the reference, batch scoring; ablations (zero-day alone, plain mean, plain max)
- `kags-drift bench`: leave-one-dataset-out benchmark of a channel-agnostic drift head across CERT, simulators and HAI
- docs/NEHPFI.md, docs/MULTIDATASET.md

## 0.5.0
- CERT data lake: bronze (raw, untouched, inventoried) -> silver (cleaned event tables with a per-reason cleaning
  report) -> gold (feature-ready person-day tables, labels, quality checks); `kags-drift prepare`
- Defaults to the dataset folder D:\\dataset (or env KAGS_CERT_DIR); refuses to mix several CERT releases; answers filtered by release
- `kags-drift cert-xcheck`: train on CERT and test on the program's synthetic CERT-format data, and the reverse
- Harder synthetic CERT-format generator (person-to-person differences, subtle insiders, decoys)

## 0.4.0
- CERT insider-threat dataset support: `kags-drift cert` (stream the raw logs, 25 daily channels per person, insider
  labels from the answers file, cross-validated by person, final model, ranked risk list), `cert-score`, `cert-sample`
- docs/CERT.md (dataset, download, run, limits)

## 0.3.0
- Optional v3 features (`--extended`): circulation (lead-lag asymmetry) and phase-field features; off by default
- Self-trimming warm-up baseline (`--robust-baseline`)
- Mergeable sufficient statistics (`mergeable.py`) and `kags-drift federate`
- `pair3` benchmark with a lead-lag-reversal attack; `evaluate --ext` ablation; results in `results/v3_pair3/`
- Docs: docs/V3.md (what was carried over from the earlier code, results, limits)

## Unreleased
- `kags-drift hai`: drift detection on the HAI industrial-control dataset (real labelled attacks), docs/HAI.md
- Replay console: alert and verdict days now agree between the queue and the case file

## 0.2.0
- Precursor signals and an "attack imminent" predictor (warn before a takeover starts)
- Baseline-creep guard (shadow baseline vs frozen anchor) against slow baseline poisoning
- Analyst workflow: ranked alert queue, tiers, reason codes, graduated actions, `resolve` with re-anchoring
- New domains: `mule` (new accounts, cohort baseline) and `pair` (maker-checker approvers)
- Multi-domain API (`?domain=`), `train-all`, `--no-signals`, CSV scoring with signal columns
- Live-bank replay demo (`kags-drift demo`) and interactive HTML console
- Docs: GAPS, INTEGRATION, SETUP; v0.1 behavior pinned by a regression test, v0.1 results kept in `results/v1/`

## 0.1.0
- Streaming causal drift kinematics (Kalman velocity/acceleration, settling vs ratcheting, drift energy)
- Labeled synthetic benchmark with an adaptive attacker, baselines, multi-seed evaluation
- FastAPI service, CLI, Docker, CI
