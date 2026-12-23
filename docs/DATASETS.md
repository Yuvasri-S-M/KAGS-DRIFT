# Datasets

## What the model needs
Per-client event sequences with timestamps, mapped to six behavior channels
(`device_novelty`, `session_hour_shift`, `nav_entropy`, `payee_novelty`, `amount_level`,
`auth_change`), **plus labeled attack onset and cash-out times** if you want to measure lead time.
No public dataset I know of has the labeled onset times, so the training set is synthetic.

## 1. Default: synthetic benchmark (used for training and all reported results)
`kags-drift simulate --clients 1200 --out data/synthetic` writes `sessions.csv.gz` and
`clients_labels.csv` (episode type, onset, cash-out, train/val/test split).
Episodes: benign, life event (settles), travel (returns), abrupt / slow / adaptive takeover.

## 2. Your own bank or project data (recommended for validation)
Map your columns to the six channels, then replay:

    kags-drift score-csv --input events.csv --client-col customer_id --time-col event_time \
        --feature-cols device_novelty,session_hour_shift,nav_entropy,payee_novelty,amount_level,auth_change

You must engineer the channel values yourself (for example "payee_novelty" = 1 if the payee is new
for that customer, "amount_level" = log amount). Needs per-client history of roughly 30+ days.
The alert threshold in the shipped artifact was calibrated on synthetic data; **recalibrate on your
own benign clients before trusting alerts**.

## 3. Public datasets for realistic benign behavior or side experiments
I could not download or verify these from my environment, so check availability and licence first.

| Dataset | Use | Limitation |
|---|---|---|
| IEEE-CIS Fraud Detection (Kaggle) | Build per-card sequences from card identifier fields; real transaction timing | Card-not-present fraud, not account takeover; no device/session channels beyond a few fields |
| Bank Account Fraud (Feedzai, NeurIPS 2022) | Monthly temporal drift in a bank setting | Account-opening fraud, application-level rows, not per-session behavior |
| CERT Insider Threat (CMU) | Staff-level logon/device/file drift | Insider setting, no payment approval pairs |
| PaySim (Kaggle) | Mobile-money transaction simulation | Most accounts appear only once, so per-client history is thin |

None of these will give you attack onset labels for takeover, so use them for benign realism and
sanity checks, not as a replacement for the labeled synthetic benchmark.

## v0.2 additions

### Precursor signals (retail, optional)
Per-session counts of `failed_logins`, `reset_requests` and `support_contacts`. Send them in the `signals`
field (API) or `--signal-cols` (CSV). The default retail model expects them; train with `--no-signals` if
you cannot supply them.

### New-account (mule) channels
`fan_in`, `pass_through`, `counterparty_novelty`, `turnover_speed`, `night_activity`, `amount_level`, one
row per account session or day. The baseline is a cohort of typical new accounts, so no history is needed.
Include legitimately unusual accounts (gig workers, small businesses) when you recalibrate, or they will
be flagged.

### Maker-checker pair channels
`checker_dwell`, `latency_vs_queue`, `session_overlap`, `amount_percentile`, `terminal_sharing`,
`approval_rate`, one row per approval batch. The entity id is the pair (for example `maker42|checker17`).
Public data for this does not exist; use your own audit logs or the synthetic benchmark.

Generate any benchmark with `kags-drift simulate --domain retail|mule|pair`.
