"""v9 study: synthetic-identity cultivation drift.

Compares, at the SAME per-person false-alarm budget:
  baseline model | + benign-maturation atlas | + cohort maturation model (this work) | both | label-free rules
and reports the three results that matter:
  1. how EARLY the cultivation is caught (before the bust-out ramp starts, and before the cash-out),
  2. whether genuine thin-file / life-event customers get MORE false alarms (fairness),
  3. how well the days left before the bust-out are predicted;
plus the late-label repair (dating the cultivation start after the bust-out is confirmed).
"""
from __future__ import annotations

import dataclasses
import os
import pickle

import numpy as np
import pandas as pd

from .atlas import ATLAS, BenignAtlas
from .cashout import eval_eta, fit_eta
from .evasion import EvasionModel
from .detectors import _smoothed_proba, _trail_mean, evaluate, fit_gbm
from .features import build_features, cohort_baseline
from .maturation import MAT, MaturationModel, infer_cultivation_start
from .persistence import persist_series
from .simulate import DOMAINS, make_benchmark
from .state import CREEP, FULL

GENUINE = ("benign", "thin_file", "life_event")


def _tab(res, fp, names, res_pre=None):
    fa = fp[fp.episode == "ALL non-attack"].set_index("detector").false_alarm_rate
    rows = []
    for n in names:
        r = res[res.detector == n]
        row = dict(detector=n, caught_before_cashout=float((r.detect_before_cashout * r.n).sum() / max(r.n.sum(), 1)),
                   median_days_early=float(r.median_lead_days.mean()), false_alarm_rate=float(fa.get(n, np.nan)))
        if res_pre is not None:
            p = res_pre[res_pre.detector == n]
            row["caught_BEFORE_bust_out_starts"] = float((p.detect_before_cashout * p.n).sum() / max(p.n.sum(), 1))
            row["median_days_before_bust_out"] = float(p.median_lead_days.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def prepare_synth(sessions, clients, dom, out_dir, key_extra="", seed=0, log=print):
    """Per-session features for the new-account world: drift + atlas + cohort maturation + (v8) hugging features. Cached."""
    cache = os.path.join(out_dir, "feats.pkl")
    key = f"v10|{key_extra}|{len(sessions)}|{dom.target_stat}"
    if os.path.exists(cache):
        try:
            blob = pickle.load(open(cache, "rb"))
            if isinstance(blob, dict) and blob.get("key") == key:
                return blob["feats"]
        except Exception:
            pass
    log("[synth] building features ...")
    base = cohort_baseline(sessions, clients, dom.dims, [], until_day=20.0)
    feats = build_features(sessions, dims=dom.dims, action_idx=dom.action_idx, base_days=dom.base_days,
                           baseline=base, signal_cols=[])
    tr_gen = clients.loc[(clients.split == "train") & (~clients.is_attack), "client_id"]
    tr_typ = clients.loc[(clients.split == "train") & (clients.episode == "benign"), "client_id"]
    feats = feats.join(BenignAtlas().fit(feats, tr_gen).features(feats))
    feats = feats.join(MaturationModel(dom.dims, seed=seed).fit(feats, tr_typ).features(feats))
    feats = feats.join(EvasionModel(dom.dims, dom.action_idx).fit(feats, tr_gen).features(feats))
    pickle.dump(dict(key=key, feats=feats), open(cache, "wb"))
    return feats


def run_synth(n_clients=1000, seed=7, fpr=0.05, m=5, out_dir="synth_out", mimic=0.0, log=print, targeted=False):
    """One attacker-skill level. ``mimic`` 0 = very clean/regular synthetic account, 1 = copies genuine noise and timing."""
    out_dir = os.path.join(out_dir, "targeted" if targeted else f"mimic_{mimic:.2f}")
    os.makedirs(out_dir, exist_ok=True)
    dom = dataclasses.replace(DOMAINS["synth"], mimic=float(mimic), target_stat=bool(targeted))
    log(f"\n================ attacker skill (mimicry) = {mimic:.2f} ================")
    sessions, clients = make_benchmark(n_clients, seed=seed, domain=dom)
    te = clients[(clients.split == "test")]
    log(f"[synth] {n_clients} accounts; test set: " + ", ".join(f"{k}={v}" for k, v in te.episode.value_counts().items()))

    feats = prepare_synth(sessions, clients, dom, out_dir, key_extra=f"{n_clients}|{seed}|{mimic}", seed=seed, log=log)

    base_cols = FULL + CREEP
    variants = {"baseline (kags-drift drift features)": base_cols,
                "+ atlas (overdue-to-settle)": base_cols + ATLAS,
                "+ maturation (cohort, this work)": base_cols + MAT,
                "+ atlas + maturation": base_cols + ATLAS + MAT}
    scores = {n: _smoothed_proba(fit_gbm(feats, clients, c, seed), feats, c) for n, c in variants.items()}
    scores["EWMA(distance) (label-free)"] = feats["ewma_d"]
    scores["Too-clean rarity alone (label-free)"] = _trail_mean(feats, "mat_rare_all")
    best = "+ atlas + maturation"
    scores[f"baseline + persistence (m={m})"] = persist_series(scores[list(variants)[0]], feats, m)
    scores[f"{best} + persistence (m={m})"] = persist_series(scores[best], feats, m)

    res, fp = evaluate(scores, feats, clients, fpr)
    pre = clients.copy()
    pre["cashout"] = pre["bust_start"].fillna(pre["cashout"])          # window ends where the bust-out ramp begins
    res_pre, _ = evaluate(scores, feats, pre, fpr)
    t1 = _tab(res, fp, list(scores), res_pre)
    log("\n[1] EARLY DETECTION at a fixed per-person false-alarm budget\n" + t1.round(3).to_string(index=False))
    t1.to_csv(os.path.join(out_dir, "early_detection.csv"), index=False)

    fair = fp[fp.episode.isin(GENUINE)].pivot(index="detector", columns="episode", values="false_alarm_rate")
    fair = fair[[g for g in GENUINE if g in fair.columns]]
    fair["thin_file_vs_benign"] = fair["thin_file"] / fair["benign"].clip(lower=0.01) if "benign" in fair else np.nan
    log("\n[2] FALSE ALARMS on genuine customers (is thin-file treated worse than typical?)\n" + fair.round(3).to_string())
    fair.to_csv(os.path.join(out_dir, "thin_file_fairness.csv"))

    cols = base_cols + ATLAS + MAT
    eta = eval_eta(fit_eta(feats, clients, cols, seed), feats, clients, cols)
    if len(eta):
        log("\n[3] DAYS LEFT BEFORE THE BUST-OUT (error in days, lower is better)\n" + eta.round(2).to_string(index=False))
        eta.to_csv(os.path.join(out_dir, "bust_out_eta.csv"), index=False)

    # late-label repair: only the confirmation (cash-out) is known when the training labels are made
    W = 14.0
    naive, inferred = clients.copy(), clients.copy()
    errs = []
    for _, r in clients[(clients.split == "train") & clients.is_attack].iterrows():
        g = feats[feats.client_id == r.client_id]
        est = min(infer_cultivation_start(g.t.to_numpy(), g.mat_innov.to_numpy(), r.cashout), r.cashout)
        inferred.loc[inferred.client_id == r.client_id, "onset"] = est
        naive.loc[naive.client_id == r.client_id, "onset"] = max(r.cashout - W, 0.0)
        errs.append((abs(est - r.onset), abs(max(r.cashout - W, 0.0) - r.onset)))
    wl = {}
    for name, c in (("oracle start-of-cultivation labels", clients), (f"naive (last {int(W)} days before confirmation)", naive),
                    ("inferred start (variance change-point)", inferred)):
        wl[name] = _smoothed_proba(fit_gbm(feats, c, cols, seed), feats, cols)
    r2, f2 = evaluate(wl, feats, clients, fpr)
    rp, _ = evaluate(wl, feats, pre, fpr)
    t4 = _tab(r2, f2, list(wl), rp).rename(columns={"detector": "training_labels"})
    e = np.array(errs)
    log("\n[4] LATE-LABEL REPAIR (training labels built from the confirmation date only)\n" + t4.round(3).to_string(index=False)
        + f"\n    median error of the start date (days): inferred={np.median(e[:, 0]):.2f}, naive={np.median(e[:, 1]):.2f}")
    t4.to_csv(os.path.join(out_dir, "late_label_repair.csv"), index=False)
    head = t1[t1.detector.isin(list(variants))].copy()
    head["mimicry"] = mimic
    head["thin_file_false_alarm"] = head.detector.map(fair["thin_file"]) if "thin_file" in fair else np.nan
    return head


def run_sweep(n_clients=1000, seed=7, fpr=0.05, m=5, out_dir="synth_out", levels=(0.0, 0.5, 0.9), log=print):
    """Robustness to attacker skill: the headline table of the study."""
    parts = [run_synth(n_clients, seed, fpr, m, out_dir, lv, log) for lv in levels]
    h = pd.concat(parts, ignore_index=True)[["mimicry", "detector", "caught_BEFORE_bust_out_starts",
                                             "median_days_before_bust_out", "false_alarm_rate", "thin_file_false_alarm"]]
    log("\n================ HEADLINE: detection of the cultivation phase as the attacker copies genuine behaviour ================\n"
        + h.round(3).to_string(index=False))
    h.to_csv(os.path.join(out_dir, "headline_by_attacker_skill.csv"), index=False)
    return h
