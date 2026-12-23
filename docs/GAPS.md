# Industry gaps and what this project does about them

Gap evidence comes from web searches I ran (research papers, patents, vendor and press articles). Some of
it is secondhand (a preprint quoting survey figures), so treat it as motivation, not proof. "What it adds"
is what the code does; whether it closes the gap in a real bank is **untested**, because everything here is
evaluated on synthetic data.

| Gap reported in the field | What the project adds | Where |
|---|---|---|
| Production ATO systems score sessions one at a time, ignoring each client's trajectory | Per-client causal kinematics (distance, velocity, acceleration, settling, drift energy) | `state.py` (v0.1, unchanged) |
| Detection after compromise, not during infiltration | Precursor signals (failed logins, reset requests, support contacts) as features, plus an "attack imminent" predictor that warns before the takeover starts | `simulate.py` signals, `detectors.py` `evaluate_imminent`, `state.py` `prec_*` |
| Slow, camouflaged attacks stay under thresholds; attackers slowly retrain the baseline | Shadow adaptive baseline vs a frozen anchor: "baseline creep" features expose steady pull away from the anchor | `state.py` `creep`, `creep_rate`, `d_adapt` |
| Genuine life events keep triggering alerts (customer friction) | Analyst "genuine" verdict re-anchors the baseline and resets drift state | `state.py` `reanchor`, `engine.py` `resolve`, `POST /v1/clients/{id}/resolve` |
| Overloaded SOC / fraud teams | Ranked alert queue with tier, transparent reason codes and a graduated recommended action | `triage.py`, `engine.py` `open_alerts`, `GET /v1/alerts` |
| Mule accounts (reported as a major problem in India, with rule-based detection giving false positives) | New-account module using a cohort baseline (no history needed), tested against legitimately atypical accounts such as gig workers | `simulate.py` `MULE`, `features.py` `cohort_baseline`, `--domain mule` |
| Corporate account takeover and approver collusion | Maker-checker pair module: the pair is the monitored entity; rubber-stamp erosion, credential sharing, noise-mimicking collusion | `simulate.py` `PAIR`, `--domain pair` |
| No shared way to measure early-warning quality | Labeled benchmarks with onset and cash-out times, lead-time metrics, equal false-alarm budget, adaptive attacker, multi-seed runs | `simulate.py`, `experiment.py` |

## Not addressed
- Real-data validation (needs bank data).
- Abrupt takeovers (a sudden multi-channel jump resembles a life-event onset until it is over).
- Production concerns: shared state store, monitoring, privacy and regulatory review, rate limiting.
- Pre-attack prediction beyond the precursor signals simulated here (for example dark-web credential leaks
  or population-level credential-stuffing waves).

## Evidence sources used (accessed 2026)
- Spatio-temporal graph learning for account takeover detection (arXiv 2509.20339): production systems score sessions independently.
- CyberAId, AI-driven cybersecurity for financial service providers (arXiv 2605.01892): SOC overload, SIEM coverage.
- AI security agent for banking (arXiv 2606.17555): limits of threshold and statistical profiling for slow attacks.
- Fraud-detection practitioner post on legacy systems detecting after compromise, and a bank patent on compromise-to-detection gaps.
- RBI MuleHunter.AI coverage (Business Standard, India AI portal): mule-account detection in India.
- US state banking regulator slides on corporate account takeover (detect theft in progress).
