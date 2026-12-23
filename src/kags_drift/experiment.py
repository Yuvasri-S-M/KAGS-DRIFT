"""
Run:  kags-drift evaluate [--domain retail|mule|pair|all] [--clients 1200] [--fpr 0.05]
                          [--seeds 7 8 9] [--out results]

Step 1  generate a calibration benchmark and find the EWMA alert threshold at the false-alarm budget
Step 2  build the final benchmark whose ADAPTIVE attackers creep to stay under 80% of that threshold
Step 3  causal features (Kalman velocity/acceleration, drift energy, settling, breadth, creep, precursors)
Step 4  train/evaluate baselines and ML models at an equal false-alarm budget
Step 5  (retail) evaluate attack PREDICTION: warning before the takeover starts, from precursor signals
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from .detectors import all_scores, evaluate, evaluate_imminent
from .features import build_features, cohort_baseline
from .simulate import DOMAINS, SIGNALS, make_benchmark


def domain_features(sessions, clients, dom, ext=False):
    """Features for a benchmark; cohort domains (new accounts) use a cohort baseline, others warm up."""
    sig = [c for c in SIGNALS if c in sessions.columns]
    base = cohort_baseline(sessions, clients, dom.dims, sig) if dom.cohort else None
    return build_features(sessions, dims=dom.dims, action_idx=dom.action_idx, base_days=dom.base_days,
                          baseline=base, signal_cols=sig, ext=ext)


def calibrate_attacker(n, fpr, seed, domain="retail"):
    """EWMA alert threshold at the false-alarm budget; the adaptive attacker hides under it."""
    dom = DOMAINS[domain] if isinstance(domain, str) else domain
    s, c = make_benchmark(n, seed=seed, domain=dom)
    f = domain_features(s, c, dom)
    mx = f.groupby("client_id")["ewma_d"].max()
    non = c.loc[~c.is_attack, "client_id"]
    return float(np.quantile(mx.loc[non], 1 - fpr))


def build_benchmark(n_clients, fpr, seed, domain="retail"):
    """Final benchmark whose adaptive attackers creep to stay under 80% of the EWMA threshold."""
    dom = DOMAINS[domain] if isinstance(domain, str) else domain
    theta = calibrate_attacker(max(n_clients // 2, 400), fpr, seed=seed + 1000, domain=dom)
    cap = max(0.8 * theta, 1.15)
    sessions, clients = make_benchmark(n_clients, seed=seed, adaptive_cap=cap, domain=dom)
    return sessions, clients, theta, cap


def plot_examples(feats, clients, path, dom):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    te = clients[clients.split == "test"]
    eps = [e for e in ("life_event", "travel", "takeover_slow", "takeover_adaptive", "atypical_stable")
           if (te.episode == e).any()][:4]
    fig, ax = plt.subplots(3, len(eps), figsize=(15, 8), sharex=True)
    for j, ep in enumerate(eps):
        row = te[te.episode == ep].iloc[0]
        g = feats[feats.client_id == row.client_id]
        ax[0, j].scatter(g.t, g.d, s=4, alpha=0.35)
        ax[0, j].plot(g.t, g.L, lw=1.5, color="C3")
        ax[1, j].plot(g.t, g.V, lw=1.2, color="C2")
        ax[1, j].axhline(0, color="k", lw=.5)
        ax[2, j].plot(g.t, g.E, lw=1.2, color="C4")
        ax[0, j].set_title(f"{ep} ({dom.labels.get(ep, ep)})", fontsize=9)
        for a in ax[:, j]:
            if row.is_attack:
                a.axvline(row.onset, color="r", ls="--", lw=.8)
                a.axvline(row.cashout, color="k", ls="--", lw=.8)
    ax[0, 0].set_ylabel("distance d (dots), Kalman level L")
    ax[1, 0].set_ylabel("drift velocity V")
    ax[2, 0].set_ylabel("drift energy E")
    for a in ax[2]:
        a.set_xlabel("day")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_results(res, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    piv = res.pivot(index="detector", columns="episode", values="detect_before_cashout")
    piv = piv[[c for c in ["takeover_abrupt", "takeover_slow", "takeover_adaptive", "takeover_coupling"] if c in piv]]
    ax = piv.plot(kind="bar", figsize=(12, 5))
    ax.set_ylabel("detected before cash-out")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def run_once(n_clients, fpr, seed, out, first, dom, ext=False, nehpfi=False):
    sessions, clients, theta, cap = build_benchmark(n_clients, fpr, seed, dom)
    print(f"  [{dom.name}] seed {seed}: EWMA threshold {theta:.3f} -> adaptive attacker distance cap {cap:.3f}",
          flush=True)
    feats = domain_features(sessions, clients, dom, ext=ext)
    if nehpfi:                                    # NEHPFI reference fitted on TRAIN-split normal entities only
        from .nehpfi import NEHPFIRef
        tr_ids = clients.loc[(clients.split == "train") & (~clients.is_attack), "client_id"].to_numpy()
        feats = feats.join(NEHPFIRef().fit_transform(feats, ["z_" + d for d in dom.dims], "client_id", tr_ids))
    if first:
        sessions.head(5000).to_csv(os.path.join(out, "sessions_sample.csv"), index=False)
        clients.to_csv(os.path.join(out, "clients_labels.csv"), index=False)
        plot_examples(feats, clients, os.path.join(out, "fig_examples.png"), dom)
    scores, imminent = all_scores(feats, clients, seed=seed, dims=dom.dims, action_idx=dom.action_idx,
                                  early_until=60.0 if not dom.cohort else 20.0)
    res, fp = evaluate(scores, feats, clients, fpr=fpr)
    imm = evaluate_imminent(imminent, feats, clients, fpr=fpr) if imminent else pd.DataFrame()
    return res.assign(seed=seed), fp.assign(seed=seed), (imm.assign(seed=seed) if len(imm) else imm)


def _summ(d, v):
    return d.groupby(["detector", "episode"])[v].agg(["mean", "std"]).reset_index()


def run_domain(dom, a):
    out = os.path.join(a.out, dom.name)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R, F, I = [], [], []
    for i, sd in enumerate(a.seeds):
        r, f, im = run_once(a.clients, a.fpr, sd, out, i == 0, dom, ext=a.ext, nehpfi=a.nehpfi)
        R.append(r)
        F.append(f)
        if len(im):
            I.append(im)
        print(f"  [{dom.name}] seed {sd} done ({time.time()-t0:.0f}s)", flush=True)
    res, fp = pd.concat(R), pd.concat(F)
    res.to_csv(os.path.join(out, "detection_results_by_seed.csv"), index=False)
    fp.to_csv(os.path.join(out, "false_alarm_results_by_seed.csv"), index=False)
    det = _summ(res, "detect_before_cashout")
    lead = _summ(res, "median_lead_days")
    far = _summ(fp, "false_alarm_rate")
    det.to_csv(os.path.join(out, "detection_summary.csv"), index=False)
    lead.to_csv(os.path.join(out, "lead_time_summary.csv"), index=False)
    far.to_csv(os.path.join(out, "false_alarm_summary.csv"), index=False)
    plot_results(res.groupby(["detector", "episode"], as_index=False)["detect_before_cashout"].mean(),
                 os.path.join(out, "fig_detection.png"), f"{dom.name}: detection before cash-out (test, equal budget)")

    def show(d, title, nd=2):
        t = d.assign(v=d["mean"].round(nd).astype(str) + " +/- " + d["std"].fillna(0).round(nd).astype(str))
        print(f"\n=== [{dom.name}] {title} (mean +/- sd over {len(a.seeds)} seeds) ===")
        print(t.pivot(index="detector", columns="episode", values="v").to_string())

    pd.set_option("display.width", 250)
    show(det, "Detected before cash-out, equal false-alarm budget")
    show(lead, "Median lead time before cash-out, days (detected cases only)", 1)
    show(far, "False-alarm rate on test non-attack clients")
    if I:
        imm = pd.concat(I)
        imm.to_csv(os.path.join(out, "prediction_results_by_seed.csv"), index=False)
        ps = imm.groupby(["detector", "episode"])[["warned_before_onset", "median_warning_days", "false_alarm_rate"]] \
                .mean().round(2)
        ps.to_csv(os.path.join(out, "prediction_summary.csv"))
        print(f"\n=== [{dom.name}] Attack PREDICTION: warned before the takeover starts (mean over seeds) ===")
        print(ps.to_string())
    print(f"\n[{dom.name}] done in {time.time()-t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="retail", choices=["retail", "mule", "pair", "pair3", "all"])
    ap.add_argument("--nehpfi", action="store_true",
                    help="v6: fuse NEHPFI (hyperbolic field, phase coherence, vortex, zero-day, interference ensemble)")
    ap.add_argument("--ext", action="store_true",
                    help="v3: add phase-field (NEHPFI) and circulation features and their ablations")
    ap.add_argument("--clients", type=int, default=1200)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for name in (["retail", "mule", "pair"] if a.domain == "all" else [a.domain]):
        run_domain(DOMAINS[name], a)
