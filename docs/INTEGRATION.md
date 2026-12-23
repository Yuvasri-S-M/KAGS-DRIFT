# Integrating kags-drift into a bank

This is a research prototype. The guide below describes how I would integrate it, step by step. None of it
has been tried in a real bank, and the numbers in the examples are illustrative. Take it to your fraud,
security, compliance and model-risk teams before acting on it.

## What it is, and what it is not

It is a **decision-support scorer** that sits beside your existing fraud engine. For each customer (or
new account, or approver pair) it watches how behavior moves away from that entity's own normal and
raises a ranked alert with reason codes and a suggested graduated action. It is not a replacement for
rules, card-fraud models or your SOC tooling, and it should not block a customer on its own.

## Where it sits

```
 mobile / internet banking, call centre, payments, auth logs
                     |
                     v
   event bus (Kafka / MQ)  -- partition by customer id so events stay in order
                     |
                     v
   feature mapper (you build this)  -> 6 behavior channels + optional precursor counts per session
                     |
                     v
   kags-drift service   POST /v1/events        (state per customer, scores, tiers, reason codes)
                     |
        +------------+-------------+
        v                          v
   case management / SOC queue    action hooks (your systems decide): step-up auth,
   GET /v1/alerts                 new-payee cool-down, high-value hold, analyst review
        ^
        |  analyst verdict: POST /v1/clients/{id}/resolve  (genuine re-anchors, fraud confirms)
```

## 1. Build the feature mapper (the real work)

The model expects six numbers per session. These are my suggested derivations, untested on real data:

| Channel | One way to compute it per session |
|---|---|
| device_novelty | share of device attributes (id, OS, browser, IP range) not seen for this customer in the last 90 days |
| session_hour_shift | how far the login hour is from this customer's usual hours (a z-score) |
| nav_entropy | how unusual the page or menu path is compared with this customer's habits |
| payee_novelty | share of payees or beneficiaries in the session that are new to this customer |
| amount_level | log of the amount compared with this customer's typical amount |
| auth_change | recent changes to credentials, contact details, device binding or recovery |

Optional precursor counts per session: failed logins, password or PIN reset requests, support-line contacts.
Send only derived numbers, not message or transaction content. For new accounts and approver pairs, see
`docs/DATASETS.md` for the channels.

## 2. Event contract

- One `POST /v1/events` per session with `client_id`, an ISO 8601 `timestamp`, `features` and optional `signals`.
- Events for one customer must arrive in time order (the service returns `409` otherwise). Partition your bus by
  customer id. Use `/v1/events/batch` for catch-up.
- A retail customer needs about 30 days of history before they are scored (`warming_up`). New accounts use a
  cohort baseline and are scored from the first event.
- Keep the signal choice consistent: a model trained with precursor signals needs them at scoring time.

## 3. Roll out in stages, with exit criteria

1. **Offline replay on history.** Replay past events (`kags-drift score-csv`) including known account-takeover
   cases. Measure, on your own data, detection before loss, warning time and false alerts. Recalibrate the
   threshold to your analyst capacity. *Exit: results you would defend to model-risk.*
2. **Shadow mode.** Score live traffic, take no action, compare with your current system. *Exit: stable alert
   volume, no operational incidents, analysts agree alerts are reviewable.*
3. **Analyst assist.** Show the ranked queue with reason codes. Feed verdicts back with `resolve`.
   *Exit: analyst override rate and time per alert acceptable.*
4. **Graduated friction.** Map tiers to actions you already trust (watch: none; high: step-up on new payees;
   critical: hold high-value transfers pending review), with a human in the loop for holds.
5. **Other modules.** New-account (mule) and maker-checker pair monitoring, each with its own shadow period.

## 4. Size the alert volume before you start

The demo's attack rate is far higher than a real bank's, so its queue is busy but manageable. In real life the
false alerts dominate. Rough arithmetic with made-up numbers: 1,000,000 monitored customers, with 0.5% of
genuine customers ever alerting over 180 days, is about 5,000 false alerts, or roughly 28 new ones a day. A 5%
budget would be ten times that. Set the threshold from analyst capacity, accept the detection you lose, and
use tiers and auto-clearing for the low tier.

## 5. Governance and compliance (check with your own teams)

- **Data protection:** derived behavior scalars are still personal data. In India, check obligations under the
  Digital Personal Data Protection Act, 2023 (purpose, retention, security) and your own privacy policy.
- **Regulatory:** check the RBI's current directions on fraud risk management and authentication for digital
  payments, and your internal model-risk policy (validation, monitoring, documentation, change control).
- **Explainability:** reason codes are heuristic rules, not model attributions. Do not present them to customers
  or regulators as the model's reasoning without validation.
- **Fairness:** life-event drift can fall unevenly (new parents, migrants, frequent travellers, gig workers).
  Measure false-alert rates by segment before enabling any customer-facing friction.
- **Human oversight:** do not let an automated alert alone freeze funds. Keep a customer appeal path.
- **Audit:** log every score, tier, action and verdict with the model and threshold version.

## 6. Operating it

- Monitor event lag, alert rate, queue size, analyst override rate, and the score distribution (the model can
  drift too). Recalibrate or retrain on a schedule, and review thresholds under change control.
- Run behind your API gateway with TLS and mTLS or an identity-aware proxy. The built-in API key is a minimum.
- Treat model and state files as code: they are pickle-based, so only load files from your own pipeline and
  consider signing them.
- Disaster recovery: state can be rebuilt by replaying the event log, so keep enough history.

## 7. What this repo still lacks for production

Shared state store and high availability (state is in one process), load testing, a tested API (the API tests
were not run in the authoring environment), observability, a case-management connector, a real feature mapper,
real labeled data, and a fairness and model-risk review. Budget for these.
