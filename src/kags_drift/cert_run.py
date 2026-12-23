"""Train and evaluate kags-drift on CERT person-level data: is this person a malicious insider?

Evaluation is cross-validated BY PERSON: every person is in the test fold exactly once, with the model and
the alert threshold fitted only on other people. Reported per detector:
  * user-level AUC (score = the person's highest daily risk)
  * flagged-any-time recall / false-alarm rate at a fixed per-person false-alarm budget
  * detected inside the true malicious window, and how many days after it began
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .cert_data import DEFAULT_DATA, DIMS
from .cert_lake import ensure_gold
from .detectors import _smoothed_proba, _trail_mean, fit_gbm
from .channels import CHAN, channel_features, fit_prototypes
from .hugging import HUG, HugBand
from .persistence import persist_series
from .features import build_features, warmup_sd_prior
from .model import load_artifact, save_artifact, train_model
from .nehpfi import NH_COLS, NEHPFIRef, ensemble_score
from .simulate import Domain
from .state import CIRC, CREEP, FULL, PHASE, STATIC

PRIMARY = "GBM drift (kags-drift)"


def make_domain(dims=DIMS):
    dims = list(dims)
    return Domain(name="cert", dims=tuple(dims), action_idx=(dims.index("usb_n"), dims.index("mail_ext")),
                  episodes=("benign", "insider"), mix=(1.0, 0.0), labels={}, T=550.0, base_days=30.0)


def _split(clients, test_ids, seed):
    c = clients.copy()
    c["split"] = "test"
    rest = c[~c.client_id.isin(test_ids)]
    tr, va = train_test_split(rest.client_id.to_numpy(), test_size=0.25, random_state=seed,
                              stratify=rest.is_attack.to_numpy())
    c.loc[c.client_id.isin(tr), "split"] = "train"
    c.loc[c.client_id.isin(va), "split"] = "val"
    return c


def _features(sessions, dom, extended, robust, shrink=True):
    prior = warmup_sd_prior(sessions, dom.dims, dom.base_days) if shrink else None
    return build_features(sessions, dims=dom.dims, action_idx=dom.action_idx, base_days=dom.base_days,
                          baseline=None, signal_cols=[], ext=extended, robust_baseline=robust, sd_prior=prior)


def _fold_scores(feats, cl, dom, seed, extended, nehpfi=False, v8=False):
    z_cols = ["z_" + d for d in dom.dims]
    sc = {"EWMA(distance)": feats["ewma_d"], "zdist (3-day mean)": _trail_mean(feats, "d")}
    tr_ids = cl.loc[(cl.split == "train") & (~cl.is_attack), "client_id"]
    tr = feats[feats.client_id.isin(tr_ids)]
    if len(tr) > 60000:
        tr = tr.sample(60000, random_state=seed)
    iso = IsolationForest(n_estimators=150, random_state=seed).fit(tr[z_cols])
    sc["IsolationForest (user-day)"] = _trail_mean(feats.assign(iso=-iso.decision_function(feats[z_cols])), "iso")
    models = {"GBM static (no drift)": STATIC, PRIMARY: FULL + CREEP}
    if extended:
        models["GBM drift + circulation/phase-field (v3)"] = FULL + CREEP + PHASE + CIRC
    if v8:
        models["GBM + channels/path/direction"] = FULL + CREEP + CHAN
        models["GBM + hug band (EWMA distance)"] = FULL + CREEP + HUG
        models["GBM + channels + hug band"] = FULL + CREEP + CHAN + HUG
    if nehpfi:
        sc["NEHPFI zero-day (label-free)"] = feats["nh_zd"]
        models["GBM + NEHPFI (KAGS x NEHPFI)"] = FULL + CREEP + NH_COLS
        if extended:
            models["GBM v3 + NEHPFI"] = FULL + CREEP + PHASE + CIRC + NH_COLS
    for name, cols in models.items():
        sc[name] = _smoothed_proba(fit_gbm(feats, cl, cols, seed), feats, cols)
    best = [n for n in ("GBM v3 + NEHPFI", "GBM drift + circulation/phase-field (v3)") if n in sc]
    for n in [PRIMARY] + best[:1]:                # a person must stay elevated for 3 days (cuts one-off spikes)
        sc[f"{n} + persistence (m=3)"] = persist_series(sc[n], feats, 3)
    if nehpfi:                                    # ablation: is the interference formula better than plain fusion?
        p, z = sc["GBM + NEHPFI (KAGS x NEHPFI)"], feats["nh_zd_p"]
        sc["Interference ensemble (GBM+NEHPFI x zero-day)"] = pd.Series(ensemble_score(p.to_numpy(), z.to_numpy()), index=feats.index)
        sc["Plain mean (GBM+NEHPFI, zero-day)"] = 0.5 * (p + z)
        sc["Plain max (GBM+NEHPFI, zero-day)"] = np.maximum(p, z)
    return sc


def _eval(feats, cl, score, fpr, fold, name):
    f = feats[["client_id", "t"]].assign(score=np.asarray(score))
    mx = f.groupby("client_id")["score"].max()
    cm = cl.set_index("client_id")
    val = cm.index[(cm.split == "val") & (~cm.is_attack)]
    thr = float(np.quantile(mx.reindex(val).dropna(), 1 - fpr))
    rows = []
    for cid, r in cm[cm.split == "test"].iterrows():
        m = float(mx.get(cid, mx.min()))
        row = dict(detector=name, fold=fold, client_id=cid, user=r.get("user", cid), is_attack=bool(r.is_attack),
                   scenario=int(r.get("scenario", 0)), max_score=m, flagged=m > thr, thr=thr, detected=False,
                   delay_days=np.nan, lead_days=np.nan, window_sessions=0)
        if r.is_attack:
            w = f[(f.client_id == cid) & (f.t >= r.onset) & (f.t <= r.cashout)]
            hit = w[w.score > thr]
            row["window_sessions"] = len(w)
            if len(hit):
                row.update(detected=True, delay_days=float(hit.t.iloc[0] - r.onset), lead_days=float(r.cashout - hit.t.iloc[0]))
        rows.append(row)
    return rows


def cross_validate(sessions, clients, dom, folds=5, fpr=0.05, seed=7, extended=False, robust=False, log=print,
                   nehpfi=False, shrink=True, v8=False):
    log("[+] building drift features for every person ...")
    feats = _features(sessions, dom, extended, robust, shrink)
    log(f"[+] {len(feats):,} monitored person-days, {feats.shape[1]} columns")
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    ids = clients.client_id.to_numpy()
    rows = []
    for k, (_, te) in enumerate(skf.split(ids, clients.is_attack.to_numpy()), 1):
        cl = _split(clients, ids[te], seed + k)
        ff = feats
        if nehpfi:                                # reference wave fitted on THIS fold's training normals only
            tr_ids = cl.loc[(cl.split == "train") & (~cl.is_attack), "client_id"].to_numpy()
            ff = feats.join(NEHPFIRef().fit_transform(feats, ["z_" + d for d in dom.dims], "client_id", tr_ids))
        if v8:                                    # channel/path/direction + hugging band, fitted on this fold's training people
            ff = ff.join(channel_features(ff, dom.dims, fit_prototypes(ff, cl, dom.dims)))
            tr_b = cl.loc[(cl.split == "train") & (~cl.is_attack), "client_id"]
            va_b = cl.loc[(cl.split == "val") & (~cl.is_attack), "client_id"]
            T = float(np.quantile(ff[ff.client_id.isin(va_b)].groupby("client_id")["ewma_d"].max(), 1 - fpr))
            ff = ff.join(HugBand().fit(ff, tr_b, "ewma_d", T).features(ff, "ewma_d"))
        scores = _fold_scores(ff, cl, dom, seed + k, extended, nehpfi, v8)
        for name, sc in scores.items():
            rows += _eval(ff, cl, sc, fpr, k, name)
        log(f"  fold {k}/{folds} done")
    return pd.DataFrame(rows)


def summarize(res):
    out = []
    for name, g in res.groupby("detector", sort=False):
        ins, ben = g[g.is_attack], g[~g.is_attack]
        aucs = [roc_auc_score(f.is_attack, f.max_score) for _, f in g.groupby("fold") if f.is_attack.nunique() == 2]
        tp, fp = int(ins.flagged.sum()), int(ben.flagged.sum())
        out.append(dict(
            detector=name, insiders=len(ins), benign=len(ben),
            auc_mean=np.mean(aucs), auc_sd=np.std(aucs),
            pr_auc=average_precision_score(g.is_attack, g.max_score),
            insiders_flagged=tp, recall_flagged=tp / max(len(ins), 1),
            benign_flagged=fp, false_alarm_rate=fp / max(len(ben), 1),
            precision=tp / max(tp + fp, 1),
            detected_in_window=int(ins.detected.sum()), recall_in_window=float(ins.detected.mean()) if len(ins) else np.nan,
            median_delay_days=float(ins.delay_days.median()), median_lead_days=float(ins.lead_days.median())))
    return pd.DataFrame(out)


def run(data_dir, out_dir, folds=5, fpr=0.05, seed=7, extended=False, robust=False, max_rows=None,
        chunk=2_000_000, min_days=45, force=False, skip_cv=False, release=None, lake=None, fmt="csv", log=print,
        nehpfi=False, shrink=True, v8=False):
    os.makedirs(out_dir, exist_ok=True)
    sessions, clients, meta = ensure_gold(data_dir, lake=lake, release=release, rebuild=force, max_rows=max_rows,
                                          chunk=chunk, min_days=min_days, fmt=fmt, log=log)
    dom = make_domain(meta["dims"])
    if clients.is_attack.sum() < 3:
        raise SystemExit("Fewer than 3 insiders matched users in the logs - check the answers file / --max-rows.")
    summ = None
    if not skip_cv:
        res = cross_validate(sessions, clients, dom, folds, fpr, seed, extended, robust, log, nehpfi, shrink, v8)
        res.to_csv(os.path.join(out_dir, "cv_user_results.csv"), index=False)
        summ = summarize(res)
        summ.to_csv(os.path.join(out_dir, "cv_summary.csv"), index=False)
        res[res.detector == PRIMARY].drop(columns=["detector"]).to_csv(os.path.join(out_dir, "cv_oof_predictions.csv"), index=False)
        _report(summ, clients, folds, fpr, out_dir)
        pd.set_option("display.width", 250)
        log("\n" + summ.round(3).to_string(index=False))
    art = _train(sessions, clients, dom, seed, fpr, extended, robust, meta, nehpfi, shrink)
    mdl = os.path.join(out_dir, "models", "cert_gbm.joblib")
    save_artifact(mdl, art)
    log(f"[+] final model (all users) saved: {mdl}")
    score_users(mdl, sessions, clients, out_dir, meta.get("day0"), log)
    return summ


def _train(sessions, clients, dom, seed, fpr, extended, robust, meta=None, nehpfi=False, shrink=True):
    cl = _split(clients, [], seed)
    return train_model(sessions, cl, fpr=fpr, seed=seed, domain=dom, dims=dom.dims, use_signals=False,
                       extended=extended, robust_baseline=robust, nehpfi=nehpfi, ensemble=nehpfi, sd_shrink=shrink,
                       trained_on=dict(dataset=(meta or {}).get("release", "?"), users=len(clients),
                                       insiders=int(clients.is_attack.sum())))


def score_frame(art, sessions, clients):
    """Score every person with a trained artifact. Returns (per-person table, threshold)."""
    feats = build_features(sessions, dims=art["dims"], action_idx=art["action_idx"], base_days=art["base_days"],
                           baseline=art["baseline"], signal_cols=[], ext=art["ext"], robust_baseline=art["robust_baseline"],
                           sd_prior=art.get("sd_prior"))
    if art.get("nehpfi_ref") is not None:
        feats = feats.join(art["nehpfi_ref"].transform(feats))
    p = _smoothed_proba(art["model"], feats, art["cols"], k=art["smooth_k"])
    if art.get("ensemble"):
        p = pd.Series(ensemble_score(p.to_numpy(), feats["nh_zd_p"].to_numpy()), index=feats.index)
    f = feats[["client_id", "t"]].assign(score=p.to_numpy())
    thr = art["threshold"]
    mx = f.groupby("client_id")["score"].max()
    first = f[f.score > thr].groupby("client_id")["t"].min()
    rows = []
    for _, r in clients.iterrows():
        cid = r["client_id"]
        row = dict(client_id=cid, user=r["user"], is_attack=bool(r["is_attack"]), episode=r["episode"],
                   max_risk=float(mx.get(cid, mx.min())), first_alert_day=float(first.get(cid, np.nan)),
                   detected=False, delay_days=np.nan)
        row["flagged"] = row["max_risk"] > thr
        if r["is_attack"]:
            w = f[(f.client_id == cid) & (f.t >= r["onset"]) & (f.t <= r["cashout"]) & (f.score > thr)]
            if len(w):
                row.update(detected=True, delay_days=float(w.t.iloc[0] - r["onset"]))
        rows.append(row)
    return pd.DataFrame(rows), thr


def score_users(model_path, sessions, clients, out_dir, day0=None, log=print):
    art = load_artifact(model_path)
    out, thr = score_frame(art, sessions, clients)
    if day0:
        out["first_alert_date"] = pd.to_datetime(day0) + pd.to_timedelta(out["first_alert_day"], unit="D")
    out = out.sort_values("max_risk", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    path = os.path.join(out_dir, "user_risk.csv")
    out.to_csv(path, index=False)
    log(f"[+] ranked list of people by risk: {path}  (threshold {thr:.3f}; {int(out.flagged.sum())} flagged of {len(out)})")
    return out


def _target_metrics(df, thr, fpr):
    ins, ben = df[df.is_attack], df[~df.is_attack]
    thr2 = float(np.quantile(ben.max_risk, 1 - fpr))
    return dict(
        auc=roc_auc_score(df.is_attack, df.max_risk), pr_auc=average_precision_score(df.is_attack, df.max_risk),
        insiders=len(ins), benign=len(ben),
        flagged_insiders=int((ins.max_risk > thr).sum()), flagged_benign=int((ben.max_risk > thr).sum()),
        detected_in_window=int(ins.detected.sum()), median_delay_days=float(ins.delay_days.median()),
        recal_flagged_insiders=int((ins.max_risk > thr2).sum()), recal_flagged_benign=int((ben.max_risk > thr2).sum()))


def cross_check(real, syn, out_dir, fpr=0.05, seed=7, extended=False, robust=False, folds=5, skip_ref=False,
                log=print, nehpfi=False, shrink=True):
    """Train on one dataset, test on the other, in both directions, with in-domain CV as the reference."""
    (rs, rc, rmeta), (ss, sc, smeta) = real, syn
    dom = make_domain(rmeta["dims"])
    os.makedirs(out_dir, exist_ok=True)
    ref = {}
    if not skip_ref:
        for name, (s, c) in {"real": (rs, rc), "synthetic": (ss, sc)}.items():
            log(f"[xcheck] in-domain {folds}-fold CV on {name} (reference) ...")
            r = summarize(cross_validate(s, c, dom, folds, fpr, seed, extended, robust, lambda *_: None, nehpfi, shrink))
            ref[name] = float(r[r.detector == PRIMARY].auc_mean.iloc[0])
    rows = []
    for tr_name, (trs, trc, trm), te_name, (tes, tec) in (
            ("real (CERT)", real, "synthetic", (ss, sc)), ("synthetic", syn, "real (CERT)", (rs, rc))):
        log(f"[xcheck] train on {tr_name}  ->  test on {te_name}")
        art = _train(trs, trc, dom, seed, fpr, extended, robust, trm, nehpfi, shrink)
        per, thr = score_frame(art, tes, tec)
        m = _target_metrics(per, thr, fpr)
        key = "real" if te_name.startswith("real") else "synthetic"
        rows.append(dict(train=tr_name, test=te_name, threshold_from_train=thr,
                         in_domain_auc_of_target=ref.get(key, np.nan), **m))
        per.to_csv(os.path.join(out_dir, f"xcheck_{tr_name.split()[0]}_to_{te_name.split()[0]}_users.csv"), index=False)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "xcheck_summary.csv"), index=False)
    L = ["# Cross-check: real CERT vs the program's synthetic CERT-format data", "",
         f"Per-person false-alarm budget {fpr:.0%}. 'Threshold from train' is the alert level fitted on the TRAINING data;",
         "'recalibrated' re-sets it on the test data's normal people (uses test labels; shows what is lost to threshold shift).", "",
         "| train -> test | user AUC | in-domain AUC of test set | insiders flagged | normal flagged | detected in window | recalibrated: insiders / normal flagged |",
         "|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        L.append(f"| {r.train} -> {r.test} | {r.auc:.3f} | {r.in_domain_auc_of_target:.3f} | "
                 f"{r.flagged_insiders}/{r.insiders} | {r.flagged_benign}/{r.benign} | {r.detected_in_window}/{r.insiders} | "
                 f"{r.recal_flagged_insiders}/{r.insiders} / {r.recal_flagged_benign}/{r.benign} |")
    L += ["", "How to read it: a model that transfers keeps a user AUC close to the in-domain reference. A high AUC with",
          "the wrong number flagged means the behavior ranking transfers but the alert level does not. The synthetic",
          "data is written by this program, so it measures transfer to its attack styles, not truth about real insiders."]
    open(os.path.join(out_dir, "xcheck_report.md"), "w", encoding="utf-8").write("\n".join(L))
    pd.set_option("display.width", 250)
    log("\n" + res.round(3).to_string(index=False))
    return res


def _report(summ, clients, folds, fpr, out_dir):
    L = ["# CERT insider-threat results (kags-drift)", "",
         f"People: {len(clients)}  |  insiders: {int(clients.is_attack.sum())}  |  {folds}-fold cross-validation by person",
         f"Alert threshold per fold: set on held-out normal people so about {fpr:.0%} of them are ever flagged.", "",
         "| detector | user AUC (mean±sd over folds) | insiders flagged | normal people flagged | precision | detected in window | median delay (days) |",
         "|---|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        L.append(f"| {r.detector} | {r.auc_mean:.3f}±{r.auc_sd:.3f} | {r.insiders_flagged}/{r.insiders} | "
                 f"{r.benign_flagged}/{r.benign} | {r.precision:.2f} | {r.detected_in_window}/{r.insiders} | "
                 f"{r.median_delay_days:.1f} |")
    L += ["", "Files: cv_user_results.csv (every held-out person, every detector), cv_oof_predictions.csv "
          "(honest out-of-fold prediction for the main model), user_risk.csv (final model, ranked list)."]
    open(os.path.join(out_dir, "cert_report.md"), "w", encoding="utf-8").write("\n".join(L))
