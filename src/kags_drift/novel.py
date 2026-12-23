"""v7 study runner: the open ideas from the prior-art review, each measured against a baseline on one entity dataset.

  atlas (overdue-to-settle)  Hawkes precursors  persistence + conformal p-values + online FDR
  onset inference            fairness audit of life-event / travel false alarms
"""
from __future__ import annotations

import hashlib
import os
import pickle

import numpy as np
import pandas as pd

from .atlas import ATLAS, BenignAtlas
from .cashout import eval_eta, fit_eta
from .evasion import CHAN, EVASION, HUG, PATH, EvasionModel
from .hugging import ThresholdProximity, fuse, score_threshold
from .detectors import _smoothed_proba, _trail_mean, evaluate, evaluate_imminent, fit_gbm
from .features import build_features, cohort_baseline
from .hawkes import HAWKES, fit_hawkes
from .onset import onset_study, weak_label_experiment
from .persistence import _gamma, fdr_study, lord_can_reject, persist_series
from .simulate import SIGNALS
from .state import CREEP, FULL, FULL_V2

GROUPS = ("benign", "life_event", "travel")


def cache_key(dom, sessions, clients, seed, shrink, hk):
    """Fingerprint of the data a feature cache was built from (a stale cache must never be reused)."""
    return hashlib.md5(repr((dom.name, tuple(dom.dims), len(sessions), round(float(sessions["t"].sum()), 3),
                             len(clients), int(clients.is_attack.sum()), seed, bool(shrink), bool(hk))).encode()
                       ).hexdigest()[:12]


def _overall(res, name):
    r = res[res.detector == name]
    return float((r.detect_before_cashout * r.n).sum() / max(r.n.sum(), 1))


def build(sessions, clients, dom, hawkes=None, shrink=False):
    sig = [c for c in SIGNALS if c in sessions.columns] if dom.signals else []
    base = cohort_baseline(sessions, clients, dom.dims, sig) if dom.cohort else None
    prior = None
    if shrink:
        from .features import warmup_sd_prior
        prior = warmup_sd_prior(sessions, dom.dims, dom.base_days)
    return build_features(sessions, dims=dom.dims, action_idx=dom.action_idx, base_days=dom.base_days,
                          baseline=base, signal_cols=sig, hawkes=hawkes, sd_prior=prior), sig


def run_novel(sessions, clients, dom, fpr=0.05, seed=7, m=5, alpha=0.2, out_dir="novel_out", log=print,
              shrink=False):
    from .universal import assign_splits
    os.makedirs(out_dir, exist_ok=True)
    if "split" not in clients.columns:
        clients = assign_splits(clients, seed)
    sig = [c for c in SIGNALS if c in sessions.columns] if dom.signals else []
    hk = None
    if sig:
        hk = fit_hawkes(sessions, clients, sig, dom.base_days, seed=seed)
        log(f"[hawkes] fitted beta={hk['beta']}/day, branching ratio={hk['nbr']}, loglik gain vs Poisson "
            f"{hk['loglik_gain_vs_poisson']:.1f}" + ("  (no self-excitation detected)" if hk["nbr"] == 0 else ""))
    key = cache_key(dom, sessions, clients, seed, shrink, hk)
    cache = os.path.join(out_dir, f"feats_{key}.pkl")          # keyed by the data: a stale cache can never be reused
    if os.path.exists(cache):
        feats = pickle.load(open(cache, "rb"))
    else:
        log("[novel] building features ...")
        feats, _ = build(sessions, clients, dom, hk, shrink)
        tr_ben = clients.loc[(clients.split == "train") & (~clients.is_attack), "client_id"]
        atlas = BenignAtlas().fit(feats, tr_ben)
        log(f"[atlas] {atlas.n_excursions} benign excursions, median duration {atlas.median_duration:.1f}")
        feats = feats.join(atlas.features(feats))
        pickle.dump(feats, open(cache, "wb"))
    base_cols = FULL_V2 if sig else FULL + CREEP
    variants = {"baseline (kags-drift v0.2 features)": base_cols, "+ atlas (overdue-to-settle)": base_cols + ATLAS}
    if sig:
        variants["+ Hawkes precursors"] = base_cols + HAWKES
        variants["+ atlas + Hawkes"] = base_cols + ATLAS + HAWKES
    scores = {n: _smoothed_proba(fit_gbm(feats, clients, c, seed), feats, c) for n, c in variants.items()}
    scores["Atlas overdue alarm alone (label-free)"] = _trail_mean(feats, "overdue_alarm")
    scores["EWMA(distance) (label-free)"] = feats["ewma_d"]
    b = list(variants)[0]
    scores[f"baseline + persistence (m={m})"] = persist_series(scores[b], feats, m)
    scores[f"+ atlas + persistence (m={m})"] = persist_series(scores["+ atlas (overdue-to-settle)"], feats, m)
    scores[f"+ atlas + hugging + persistence (m={m})"] = persist_series(scores["+ atlas + hugging (monotone)"], feats, m)
    # v10: the threshold-proximity ("hugging") statistic on the baseline score, alone and fused with it
    gen_tr = clients.loc[(clients.split == "train") & (~clients.is_attack), "client_id"]
    gen_val = clients.loc[(clients.split == "val") & (~clients.is_attack), "client_id"]
    sb = scores[b]
    tpd = ThresholdProximity(seed=seed).fit(feats, sb.to_numpy(), gen_tr, score_threshold(feats, sb, gen_val, fpr)).transform(
        feats, sb.to_numpy())["tpd_evidence"]
    scores["Threshold-proximity statistic alone"] = tpd
    scores["baseline OR threshold-proximity"] = fuse(sb, tpd, feats, gen_val, fpr)
    res, fp = evaluate(scores, feats, clients, fpr)
    all_fp = fp[fp.episode == "ALL non-attack"].set_index("detector").false_alarm_rate
    tab = pd.DataFrame([dict(detector=n, detection=_overall(res, n), false_alarm_rate=float(all_fp.get(n, np.nan)))
                        for n in scores])
    log("\n[1] detection at a fixed per-person false-alarm budget\n" + tab.round(3).to_string(index=False))

    fair = fp[fp.episode.isin(GROUPS)].pivot(index="detector", columns="episode", values="false_alarm_rate")
    fair = fair.reindex(columns=[g for g in GROUPS if g in fair.columns])
    if fair.shape[1] > 1:
        fair["disparity_max_over_min"] = fair.max(axis=1) / fair.min(axis=1).clip(lower=0.01)
    log("\n[2] false-alarm rate by genuine-behavior group (fairness of life-event / travel alarms)\n" + fair.round(3).to_string())

    fdr = {n: fdr_study(feats, clients, scores[n], m, alpha, fpr).assign(score=n)
           for n in (b, "+ atlas (overdue-to-settle)")}
    fdr = pd.concat(fdr.values(), ignore_index=True)
    log(f"\n[3] persistence + conformal p-values + online FDR (alpha={alpha:g})\n" +
        fdr[["score", "persistence_m", "rule", "alarms", "false", "fdp", "power", "benign_alarm_rate"]].round(3).to_string(index=False))

    n_null = int(fdr["null_size"].iloc[0])
    if not lord_can_reject(n_null, alpha):
        log(f"    note: LORD++ cannot raise any alarm here. The calibration set has only {n_null} normal clients, so the "
            f"smallest possible p-value ({1.0 / (n_null + 1):.4f}) is above LORD++'s first test level "
            f"({float(_gamma(1)) * alpha / 2:.4f}). 0 alarms is a size limit, not a detection result; use more clients.")

    d, summ = onset_study(feats, clients, scores[b], fpr)
    log(f"\n[4] onset inference on {summ['detected']} detected test attackers: " +
        ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in summ.items()))
    weak, wsum = weak_label_experiment(feats, clients, base_cols, seed, fpr)
    log("    training with delayed labels\n" + weak.round(3).to_string(index=False) + f"\n    {wsum}")

    imm = None
    if sig:
        isc = {}
        for name, cols in (("baseline", base_cols), ("+ Hawkes", base_cols + HAWKES)):
            g = fit_gbm(feats, clients, cols, seed, target="imminent", window=5.0)
            isc[f"imminent GBM {name}"] = _smoothed_proba(g, feats, cols)
        imm = evaluate_imminent(isc, feats, clients, fpr)
        log("\n[5] early warning (alert in the 5 days BEFORE the takeover starts)\n" + imm.round(3).to_string(index=False))

    tab.to_csv(os.path.join(out_dir, "detection.csv"), index=False)
    fair.to_csv(os.path.join(out_dir, "fairness_by_group.csv"))
    fdr.to_csv(os.path.join(out_dir, "fdr_study.csv"), index=False)
    d.to_csv(os.path.join(out_dir, "onset_inference.csv"), index=False)
    weak.to_csv(os.path.join(out_dir, "weak_labels.csv"), index=False)
    if imm is not None:
        imm.to_csv(os.path.join(out_dir, "early_warning.csv"), index=False)
    return dict(detection=tab, fairness=fair, fdr=fdr, onset=summ, weak=weak, imminent=imm, hawkes=hk)
