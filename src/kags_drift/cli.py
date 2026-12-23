"""Command line: simulate | train | train-all | plot-model | evaluate | demo | federate | prepare | cert | cert-xcheck | cert-sample | cert-score | hai | score-csv | serve"""
from __future__ import annotations

import argparse
import os
import sys

DOMAINS = ["retail", "mule", "pair"]
ALL_DOMAINS = DOMAINS + ["pair3"]


def _default_model_path(domain, out_dir="models"):
    return os.path.join(out_dir, "gbm.joblib" if domain == "retail" else f"gbm_{domain}.joblib")


def _simulate(a):
    from .experiment import build_benchmark
    os.makedirs(a.out, exist_ok=True)
    sessions, clients, theta, cap = build_benchmark(a.clients, a.fpr, a.seed, a.domain)
    sessions.to_csv(os.path.join(a.out, "sessions.csv.gz"), index=False)
    clients.to_csv(os.path.join(a.out, "clients_labels.csv"), index=False)
    print(f"[{a.domain}] wrote {len(sessions)} sessions for {len(clients)} entities to {a.out} "
          f"(adaptive attacker distance cap {cap:.2f})")


def _train_one(domain, clients, fpr, seed, out, use_signals=True, extended=False, robust=False, ensemble=False):
    from .experiment import build_benchmark
    from .model import save_artifact, train_model
    sessions, cl, theta, cap = build_benchmark(clients, fpr, seed, domain)
    art = train_model(sessions, cl, fpr=fpr, seed=seed, domain=domain, use_signals=use_signals,
                      extended=extended, robust_baseline=robust, ensemble=ensemble,
                      trained_on=dict(source="synthetic", domain=domain, clients=clients, seed=seed))
    save_artifact(out, art)
    model_type = "Ensemble (HGB+RF+LR+DT+GBC)" if ensemble else "Single GBM"
    print(f"[{domain}] saved {model_type} model to {out}  (alert threshold {art['threshold']:.4f} at {fpr:.0%} "
          f"false-alarm budget)", flush=True)


def _train(a):
    _train_one(a.domain, a.clients, a.fpr, a.seed, a.out or _default_model_path(a.domain), not a.no_signals,
               extended=a.extended, robust=a.robust_baseline, ensemble=a.ensemble)


def _train_all(a):
    for d in DOMAINS:
        _train_one(d, a.clients, a.fpr, a.seed, _default_model_path(d, a.out_dir))


def _plot_model(a):
    from .model_plots import run_plot_model

    paths = []
    if a.all_domains:
        for d in DOMAINS:
            p = _default_model_path(d, a.models_dir)
            if os.path.isfile(p):
                paths.append((d, p))
        if not paths:
            sys.exit(f"No joblib models under {a.models_dir}/ (run kags-drift train-all first)")
    else:
        path = a.model or _default_model_path(a.domain, a.models_dir)
        if not os.path.isfile(path):
            sys.exit(f"Model not found: {path}  (train with kags-drift train --domain {a.domain})")
        paths = [(a.domain, path)]

    for dom, path in paths:
        out = os.path.join(a.out, dom) if a.all_domains else a.out
        run_plot_model(path, out, clients=a.clients, seed=a.seed, fpr=a.fpr, show=a.show)
        print(f"[{dom}] plots written to {os.path.abspath(out)}")


def _evaluate(a):
    from .experiment import main as run
    run(a.rest)


def _score_csv(a):
    import pandas as pd
    from .engine import DriftEngine
    from .ingest import load_events
    from .model import load_artifact
    eng = DriftEngine(load_artifact(a.model or _default_model_path(a.domain)))
    cols = a.feature_cols.split(",")
    sig = [c for c in (a.signal_cols or "").split(",") if c]
    if sorted(cols) != sorted(eng.dims):
        sys.exit(f"--feature-cols must name exactly the model's channels: {eng.dims}")
    if sig and not eng.signals:
        sys.exit(f"the {eng.domain} model takes no precursor signals")
    ev = load_events(a.input, a.client_col, a.time_col, cols, a.time_unit, signal_cols=sig)
    rows = []
    for r in ev.itertuples(index=False):
        res = eng.ingest(r.client_id, r.t, {c: getattr(r, c) for c in cols},
                         {c: getattr(r, c) for c in sig} if sig else None)
        rows.append(dict(client_id=r.client_id, t_day=r.t, status=res.status, score=res.score,
                         alert=res.alert, tier=res.tier, reasons=";".join(res.reasons)))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    n_alert = out[out.alert].client_id.nunique()
    print(f"scored {len(out)} events for {out.client_id.nunique()} entities; {n_alert} alerted -> {a.out}")


def _demo(a):
    from . import demo as dm
    if a.api:
        backend = dm.HttpBackend(a.api, a.api_key)
        print(f"Replaying a simulated bank into {a.api}")
    else:
        from .engine import DriftEngine
        from .model import load_artifact, save_artifact, train_model
        from .experiment import build_benchmark
        path = a.model or _default_model_path("retail")
        if not os.path.exists(path):
            print(f"No model at {path}: training a demo model on synthetic data (about a minute)...", flush=True)
            s, c, _, _ = build_benchmark(a.train_clients, 0.05, 7, "retail")
            save_artifact(path, train_model(s, c, fpr=0.05, seed=7))
        backend = dm.LocalBackend(DriftEngine(load_artifact(path)))
        print(f"Replaying a simulated bank through the local engine ({path})")
    sessions, clients = dm.make_bank(a.customers, a.seed)
    res = dm.replay(sessions, clients, backend, speed=a.speed, verbose=not a.quiet)
    summ = dm.summarize(res)
    dm.print_summary(summ)
    json_path = a.dashboard_json or (os.path.splitext(a.html_out)[0] + ".json" if a.html_out else None)
    if json_path:
        dm.export_dashboard_json(res, summ, json_path)
        print(f"dashboard data written to {json_path}")
    if a.html_out:
        dm.build_console_html(json_path, a.html_out)
        print(f"replay console written to {a.html_out}  (open it in a browser)")


def _federate(a):
    import numpy as np
    from .experiment import build_benchmark
    from .features import cohort_baseline
    from .mergeable import federated_cohort_baseline
    from .simulate import DOMAINS as DM
    sessions, cl, _, _ = build_benchmark(a.clients, 0.05, a.seed, "mule")
    dom = DM["mule"]
    pooled = cohort_baseline(sessions, cl, dom.dims, signals=())
    ids = cl.loc[(cl.split == "train") & (cl.episode == "benign"), "client_id"].to_numpy()
    g = sessions[sessions.client_id.isin(ids) & (sessions.t < 20.0)]
    parts = [g[g.client_id.isin(ch)][list(dom.dims)].to_numpy() for ch in np.array_split(ids, a.parties)]
    fed = federated_cohort_baseline(parts)
    print(f"{a.parties} parties, rows per party: {[len(p) for p in parts]} (raw rows never leave a party)")
    print("round 1: each party sends (count, sum, sum of outer products); round 2: (count, sum d, sum d^2)")
    for k in ("mu", "sd"):
        print(f"{k}: max |federated - pooled| = {np.abs(np.array(fed[k]) - np.array(pooled[k])).max():.2e}")
    print(f"L0: {fed['L0']:.6f} vs {pooled['L0']:.6f}   r: {fed['r']:.6f} vs {pooled['r']:.6f}")


def _lake_args(a):
    return dict(release=a.release, lake=a.lake, fmt=a.format)


def _prepare(a):
    import pandas as pd
    from .cert_lake import ensure_gold
    dr = None
    if a.date_min or a.date_max:
        dr = (pd.Timestamp(a.date_min or "2000-01-01"), pd.Timestamp(a.date_max or "2035-12-31"))
    ensure_gold(a.data, rebuild=a.force, stage=a.stage, max_rows=a.max_rows, chunk=a.chunk, min_days=a.min_days,
                date_range=dr, **_lake_args(a))


def _cert(a):
    from .cert_run import run
    run(a.data, a.out, folds=a.folds, fpr=a.fpr, seed=a.seed, extended=a.extended, robust=a.robust_baseline,
        max_rows=a.max_rows, chunk=a.chunk, min_days=a.min_days, force=a.force, skip_cv=a.skip_cv,
        nehpfi=a.nehpfi, shrink=not a.no_shrink, v8=a.v8, **_lake_args(a))


def _cert_xcheck(a):
    import tempfile
    from .cert_data import make_sample
    from .cert_lake import ensure_gold
    from .cert_run import cross_check
    real = ensure_gold(a.data, rebuild=a.force, max_rows=a.max_rows, chunk=a.chunk, min_days=a.min_days,
                       **_lake_args(a))
    syn_dir = os.path.join(a.out, "synthetic_cert")
    if a.force or not os.path.isdir(os.path.join(syn_dir, "_lake")):
        make_sample(syn_dir, a.syn_users, a.syn_days, seed=a.syn_seed)
        print(f"[+] generated synthetic CERT-format data ({a.syn_users} users, {a.syn_days} days) in {syn_dir}")
    syn = ensure_gold(syn_dir, rebuild=a.force, min_days=a.min_days, release=None, lake=None, fmt=a.format)
    cross_check(real, syn, a.out, fpr=a.fpr, seed=a.seed, extended=a.extended, robust=a.robust_baseline,
                folds=a.folds, skip_ref=a.skip_ref, nehpfi=a.nehpfi, shrink=not a.no_shrink)


def _bench(a):
    from .cert_data import make_sample
    from .cert_lake import ensure_gold
    from .cert_run import make_domain
    from .universal import entity_dataset, hai_dataset, lodo, sim_dataset, write_report
    ds = []
    for name in [x for x in a.sim.split(",") if x]:
        print(f"[bench] simulating {name} ({a.clients} clients)")
        ds.append(sim_dataset(name, a.clients, a.seed, a.ext, a.nehpfi))
    if not a.no_cert:
        data = a.cert_data
        if data == "SAMPLE":
            data = os.path.join(a.out, "cert_sample")
            make_sample(data, 150, 240, seed=a.seed)
        s, c, meta = ensure_gold(data, rebuild=a.force, release=a.release, lake=a.lake, fmt=a.format,
                                 max_rows=a.max_rows, min_days=45)
        ds.append(entity_dataset("cert", s, c, make_domain(meta["dims"]), a.ext, a.nehpfi, a.seed, shrink=True))
    if a.hai_data:
        ds.append(hai_dataset(a.hai_data, max_rows=a.max_rows, ext=a.ext, nehpfi=a.nehpfi))
    if len(ds) < 2:
        raise SystemExit("Need at least two datasets (e.g. --sim retail,mule plus CERT or HAI).")
    res = lodo(ds, a.ext, a.nehpfi, a.fpr, a.alerts_per_day, seed=a.seed)
    write_report(res, a.out, a.ext, a.nehpfi, a.fpr, a.alerts_per_day)
    print(f"[bench] wrote {a.out}/bench_report.md")


def _synth(a):
    from .synth_study import run_sweep
    run_sweep(a.clients, a.seed, a.fpr, a.m, a.out, tuple(float(x) for x in a.mimic.split(',')))


def _evidence(a):
    from .evidence import run_evidence
    run_evidence(tuple(int(x) for x in a.seeds.split(",")), a.clients, a.fpr, a.out, not a.skip_hugging)


def _novel(a):
    from .cert_data import make_sample
    from .cert_lake import ensure_gold
    from .cert_run import make_domain
    from .experiment import build_benchmark
    from .novel import run_novel
    from .simulate import DOMAINS as DM
    if a.cert_data:
        data = a.cert_data
        if data == "SAMPLE":
            data = os.path.join(a.out, "cert_sample")
            make_sample(data, 150, 240, seed=a.seed)
        s, c, meta = ensure_gold(data, release=a.release, lake=a.lake, fmt=a.format, max_rows=a.max_rows)
        run_novel(s, c, make_domain(meta["dims"]), a.fpr, a.seed, a.m, a.alpha, a.out, shrink=True)
    else:
        dom = DM[a.domain]
        s, c, _, _ = build_benchmark(a.clients, 0.05, a.seed, dom)
        run_novel(s, c, dom, a.fpr, a.seed, a.m, a.alpha, a.out)


def _cert2bank(a):
    from .cert2bank import run_cert2bank
    sims = [x for x in a.sim.split(",") if x]
    run_cert2bank(
        data_dir=a.data,
        out_dir=a.out,
        sims=sims,
        clients=a.clients,
        seed=a.seed,
        fpr=a.fpr,
        evaders=a.evaders,
        rounds=0 if a.no_self else a.rounds,
        ext=a.extended,
        nehpfi=a.nehpfi,
        sigma=a.sigma,
    )


def _hug(a):
    from .redteam import run_hug
    run_hug(a.clients, a.seed, a.evaders, a.out, a.fpr, a.sigma, a.stage)


def _cert_sample(a):
    from .cert_data import make_sample
    n, k = make_sample(a.out, a.users, a.days, seed=a.seed, hard=not a.easy)
    print(f"wrote a CERT-format STAND-IN dataset ({n} users, {k} insiders) to {a.out}. It is synthetic, not CERT.")


def _cert_score(a):
    from .cert_lake import ensure_gold
    from .cert_run import score_users
    s, c, meta = ensure_gold(a.data, rebuild=False, **_lake_args(a))
    os.makedirs(a.out, exist_ok=True)
    score_users(a.model, s, c, a.out, meta.get("day0"))


def _hai(a):
    import pandas as pd
    from .hai import run_hai
    summary, res, thr = run_hai(a.data, window=a.window, alerts_per_day=a.alerts_per_day, max_rows=a.max_rows,
                                out_dir=a.out, grace_min=a.grace_min)
    pd.set_option("display.width", 200)
    print(f"\n=== HAI: which detector catches the attacks, with about {a.alerts_per_day:g} false alarm(s) a day? ===")
    print(summary.round(2).to_string(index=False))
    print("\ncaught = the detector raised an alarm while the attack was running. Delay is in minutes.")
    print("Detectors with a long memory (drift energy, baseline creep) stay high for hours after an attack, so they can")
    print("show many false alarms on the test files even when they look fine on the normal validation file.")
    print(f"Tables and a figure were written to the folder: {a.out}")


def _serve(a):
    import uvicorn
    if a.model:
        os.environ["KAGS_MODEL_PATH"] = a.model
    uvicorn.run("kags_drift.api:app", host=a.host, port=a.port, workers=1)


def main(argv=None):
    from .cert_data import DEFAULT_DATA
    p = argparse.ArgumentParser(prog="kags-drift", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    dom = dict(choices=ALL_DOMAINS, default="retail")

    s = sub.add_parser("simulate", help="write a labeled synthetic benchmark")
    s.add_argument("--domain", **dom)
    s.add_argument("--clients", type=int, default=1200); s.add_argument("--fpr", type=float, default=0.05)
    s.add_argument("--seed", type=int, default=7); s.add_argument("--out", default="data/synthetic")
    s.set_defaults(fn=_simulate)

    s = sub.add_parser("train", help="train + calibrate the alert model for one domain")
    s.add_argument("--domain", **dom)
    s.add_argument("--clients", type=int, default=1200); s.add_argument("--fpr", type=float, default=0.05)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", default=None, help="default models/gbm.joblib (retail) or models/gbm_<domain>.joblib")
    s.add_argument("--no-signals", action="store_true",
                   help="train without precursor features (use when you cannot supply failed-login / reset / contact counts)")
    s.add_argument("--extended", action="store_true",
                   help="v3: add phase-field (NEHPFI) and circulation features")
    s.add_argument("--robust-baseline", action="store_true",
                   help="v3: self-trimming warm-up baseline (resists an attacker present during warm-up)")
    s.add_argument("--ensemble", action="store_true",
                   help="use an ensemble of multiple models (HGB, RF, LR, DT, GBC) for better accuracy")
    s.set_defaults(fn=_train)

    s = sub.add_parser("train-all", help="train retail, mule and pair models")
    s.add_argument("--clients", type=int, default=1200); s.add_argument("--fpr", type=float, default=0.05)
    s.add_argument("--seed", type=int, default=7); s.add_argument("--out-dir", default="models")
    s.set_defaults(fn=_train_all)

    s = sub.add_parser(
        "plot-model",
        help="graphs for a saved joblib model: feature importance, ROC/PR, threshold, detection, kinematics",
    )
    s.add_argument("--model", default=None, help="path to gbm*.joblib (default models/gbm.joblib for retail)")
    s.add_argument("--domain", choices=DOMAINS, default="retail", help="used with default model path when --model omitted")
    s.add_argument("--models-dir", default="models", help="folder holding gbm.joblib / gbm_mule.joblib / gbm_pair.joblib")
    s.add_argument("--all-domains", action="store_true", help="plot every model found under --models-dir")
    s.add_argument("--out", default="model_plots", help="output folder for PNGs and CSV summaries")
    s.add_argument("--clients", type=int, default=1200, help="synthetic benchmark size (overridden by artifact metadata)")
    s.add_argument("--fpr", type=float, default=0.05)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--show", action="store_true", help="open interactive matplotlib windows (default: save PNGs only)")
    s.set_defaults(fn=_plot_model)

    s = sub.add_parser("evaluate", help="multi-seed experiment (--domain retail|mule|pair|all, other args as "
                                        "in experiment.py: --clients --fpr --seeds --out)")
    s.set_defaults(fn=_evaluate)

    s = sub.add_parser("demo", help="replay a simulated bank through the engine (local or --api URL)")
    s.add_argument("--customers", type=int, default=150); s.add_argument("--seed", type=int, default=21)
    s.add_argument("--model", default=None); s.add_argument("--train-clients", type=int, default=600)
    s.add_argument("--speed", type=float, default=0.0, help="seconds to pause per simulated day (0 = fast)")
    s.add_argument("--api", default=None, help="base URL of a running `kags-drift serve`, e.g. http://localhost:8000")
    s.add_argument("--api-key", default=None); s.add_argument("--quiet", action="store_true")
    s.add_argument("--dashboard-json", default=None, help="write data for the HTML replay console")
    s.add_argument("--html-out", default=None, help="write the self-contained HTML replay console (needs a repo checkout)")
    s.set_defaults(fn=_demo)

    s = sub.add_parser("federate", help="demo: build a cohort baseline from several parties via mergeable statistics")
    s.add_argument("--parties", type=int, default=4); s.add_argument("--clients", type=int, default=600)
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=_federate)

    def lake_opts(s, with_build=True):
        s.add_argument("--data", default=DEFAULT_DATA, help=f"CERT folder (default {DEFAULT_DATA}, or env KAGS_CERT_DIR)")
        s.add_argument("--release", default=None, help="e.g. r4.2 - required if several releases are in the folder")
        s.add_argument("--lake", default=None, help="where bronze/silver/gold are written (default <data>/_lake/<release>)")
        s.add_argument("--format", choices=["csv", "parquet"], default="csv",
                       help="table format; parquet needs `pip install pyarrow`")
        if with_build:
            s.add_argument("--max-rows", type=int, default=None, help="read only this many rows per log (quick trial)")
            s.add_argument("--chunk", type=int, default=2_000_000); s.add_argument("--min-days", type=int, default=45)
            s.add_argument("--force", action="store_true", help="rebuild the tables from the raw logs")

    def model_opts(s):
        s.add_argument("--folds", type=int, default=5); s.add_argument("--fpr", type=float, default=0.05)
        s.add_argument("--seed", type=int, default=7)
        s.add_argument("--extended", action="store_true", help="add circulation / phase-field features")
        s.add_argument("--robust-baseline", action="store_true")
        s.add_argument("--nehpfi", action="store_true", help="add NEHPFI (hyperbolic field / coherence / zero-day) x KAGS fusion")
        s.add_argument("--v8", action="store_true", help="add channel/path/direction and threshold-hugging features")
        s.add_argument("--no-shrink", action="store_true", help="turn OFF the cohort variance shrinkage (for comparison)")

    s = sub.add_parser("prepare", help="CERT bronze -> silver (clean) -> gold (feature-ready) tables")
    lake_opts(s)
    s.add_argument("--stage", choices=["bronze", "silver", "gold", "all"], default="all")
    s.add_argument("--date-min", default=None); s.add_argument("--date-max", default=None)
    s.set_defaults(fn=_prepare)

    s = sub.add_parser("cert", help="train + evaluate on the CERT insider-threat dataset (is this person malicious?)")
    lake_opts(s); model_opts(s)
    s.add_argument("--out", default="cert_out"); s.add_argument("--skip-cv", action="store_true")
    s.set_defaults(fn=_cert)

    s = sub.add_parser("cert-xcheck", help="train on CERT, test on the program's synthetic data, and the reverse")
    lake_opts(s); model_opts(s)
    s.add_argument("--out", default="cert_xcheck_out")
    s.add_argument("--syn-users", type=int, default=300); s.add_argument("--syn-days", type=int, default=300)
    s.add_argument("--syn-seed", type=int, default=11)
    s.add_argument("--skip-ref", action="store_true", help="skip the in-domain cross-validation references (faster)")
    s.set_defaults(fn=_cert_xcheck)

    s = sub.add_parser("bench", help="leave-one-dataset-out: train a drift head on some datasets, test on another")
    lake_opts(s)
    s.add_argument("--cert-data", default=DEFAULT_DATA, help='CERT folder, or SAMPLE for the built-in stand-in')
    s.add_argument("--no-cert", action="store_true"); s.add_argument("--hai-data", default=None, help="folder with HAI train*/test* files")
    s.add_argument("--sim", default="retail,mule,pair3", help="comma list of simulator domains ('' for none)")
    s.add_argument("--clients", type=int, default=400); s.add_argument("--seed", type=int, default=7)
    s.add_argument("--fpr", type=float, default=0.05); s.add_argument("--alerts-per-day", type=float, default=2.0)
    s.add_argument("--ext", action="store_true"); s.add_argument("--nehpfi", action="store_true")
    s.add_argument("--out", default="bench_out")
    s.set_defaults(fn=_bench)

    sy = sub.add_parser("synth", help="v9: synthetic-identity cultivation drift (cohort maturation model) vs standard detectors")
    sy.add_argument("--clients", type=int, default=1000); sy.add_argument("--seed", type=int, default=7)
    sy.add_argument("--fpr", type=float, default=0.05); sy.add_argument("--m", type=int, default=5)
    sy.add_argument("--mimic", default="0,0.5,0.9", help="attacker skill levels to test, 0 = very clean .. 1 = copies genuine noise")
    sy.add_argument("--out", default="synth_out"); sy.set_defaults(fn=_synth)
    ev = sub.add_parser("evidence", help="v10: multi-seed evidence study (ablations, targeted attacker, hugging-statistic test, attorney brief)")
    ev.add_argument("--seeds", default="7,11,13"); ev.add_argument("--clients", type=int, default=500)
    ev.add_argument("--fpr", type=float, default=0.05); ev.add_argument("--out", default="evidence_out")
    ev.add_argument("--skip-hugging", action="store_true", help="skip the retail threshold-hugging test (faster)")
    ev.set_defaults(fn=_evidence)
    s = sub.add_parser("novel", help="v7 study: atlas, Hawkes precursors, persistence + online FDR, onset inference, fairness")
    lake_opts(s)
    s.add_argument("--domain", default="retail", choices=["retail", "mule", "pair", "pair3"])
    s.add_argument("--clients", type=int, default=400); s.add_argument("--seed", type=int, default=7)
    s.add_argument("--cert-data", default=None, help="run on CERT instead of a simulator (folder, or SAMPLE)")
    s.add_argument("--fpr", type=float, default=0.05); s.add_argument("--m", type=int, default=5, help="persistence length")
    s.add_argument("--alpha", type=float, default=0.2, help="online FDR level"); s.add_argument("--out", default="novel_out")
    s.set_defaults(fn=_novel)

    s = sub.add_parser("hug", help="threshold hugging: red-team an oracle evader against baseline, hug-aware and randomised detectors")
    s.add_argument("--clients", type=int, default=250); s.add_argument("--seed", type=int, default=7)
    s.add_argument("--evaders", type=int, default=6, help="evaders per attack type"); s.add_argument("--fpr", type=float, default=0.05)
    s.add_argument("--sigma", type=float, default=0.25, help="spread of the randomised threshold (log scale)")
    s.add_argument("--stage", choices=["fit", "redteam", "all"], default="all"); s.add_argument("--out", default="hug_out")
    s.set_defaults(fn=_hug)

    s = sub.add_parser("cert2bank", help="train on ALL CERT threats, adapt to bank domains, and red-team threshold hugging")
    lake_opts(s, with_build=False)
    model_opts(s)
    s.add_argument("--sim", default="retail,mule,pair", help="comma list of bank simulator domains")
    s.add_argument("--clients", type=int, default=800)
    s.add_argument("--evaders", type=int, default=6); s.add_argument("--rounds", type=int, default=3, help="self-training rounds on target benign")
    s.add_argument("--no-self", action="store_true", help="disable self-training (use target benign only)")
    s.add_argument("--sigma", type=float, default=0.25, help="randomised threshold spread (log scale)")
    s.add_argument("--out", default="cert2bank_out")
    s.set_defaults(fn=_cert2bank)

    s = sub.add_parser("cert-sample", help="write a tiny CERT-format synthetic stand-in to test the pipeline")
    s.add_argument("--out", default="data/cert_sample"); s.add_argument("--users", type=int, default=150)
    s.add_argument("--days", type=int, default=240); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--easy", action="store_true", help="skip the decoys and subtle insiders")
    s.set_defaults(fn=_cert_sample)

    s = sub.add_parser("cert-score", help="re-score every person with a saved CERT model")
    lake_opts(s, with_build=False)
    s.add_argument("--model", required=True); s.add_argument("--out", default="cert_out")
    s.set_defaults(fn=_cert_score)

    s = sub.add_parser("hai", help="test drift detection on the HAI industrial-control dataset (real labelled attacks)")
    s.add_argument("--data", required=True, help="folder holding train*.csv and test*.csv, e.g. the hai-20.07 folder")
    s.add_argument("--window", type=float, default=10.0, help="seconds per window (default 10)")
    s.add_argument("--alerts-per-day", type=float, default=2.0, help="false alarms allowed per day (default 2)")
    s.add_argument("--grace-min", type=float, default=30.0, help="minutes after an attack ignored when counting false alarms")
    s.add_argument("--max-rows", type=int, default=None, help="read only this many rows per file (for a quick trial)")
    s.add_argument("--out", default="hai_out")
    s.set_defaults(fn=_hai)

    s = sub.add_parser("score-csv", help="replay a CSV event log through the engine")
    s.add_argument("--domain", **dom)
    s.add_argument("--model", default=None); s.add_argument("--input", required=True)
    s.add_argument("--client-col", required=True); s.add_argument("--time-col", required=True)
    s.add_argument("--feature-cols", required=True, help="comma-separated; must match the model's channels")
    s.add_argument("--signal-cols", default="", help="optional precursor count columns (retail)")
    s.add_argument("--time-unit", default="auto"); s.add_argument("--out", default="scores.csv")
    s.set_defaults(fn=_score_csv)

    s = sub.add_parser("serve", help="run the HTTP API (set KAGS_MODEL_PATH_MULE / _PAIR for other domains)")
    s.add_argument("--model", default=None); s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=_serve)

    a, rest = p.parse_known_args(argv)
    a.rest = rest
    if rest and a.cmd != "evaluate":
        p.error(f"unrecognized arguments: {' '.join(rest)}")
    a.fn(a)


if __name__ == "__main__":
    main()
