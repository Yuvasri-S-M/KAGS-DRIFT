"""
Leave-one-dataset-out (LODO) benchmark: does drift learned on OTHER datasets transfer to this one?

kags-drift's per-entity features (distance, velocity, acceleration, drift energy, creep, and optionally the
circulation / phase-field / NEHPFI scores) are scalar summaries that do not depend on how many channels an
entity has or what they mean. So one gradient-boosting "drift head" can be trained on pooled rows from
different worlds (CERT insiders, the program's bank simulators, a HAI industrial plant) and tested on a world
it never saw. Thresholds are always set on the TARGET's own normal data (no label peeking beyond "this part is
normal"), so differences come from the learned ranking, not from threshold luck.

Entity datasets (CERT, simulators): per-person AUC and detection inside the malicious window.
Stream dataset (HAI): attack episodes caught at a fixed false-alarm rate per day.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .cert_run import _eval, _split
from .detectors import label_active
from .experiment import build_benchmark, domain_features
from .hai import (calibrate, episodes, evaluate_stream, find_files, fit_normal, make_baseline, read_hai,
                  sensor_groups, stream_features, to_channels)
from .nehpfi import NH_COLS, NEHPFIRef
from .simulate import DOMAINS
from .state import CIRC, CREEP, FULL, PHASE


def agnostic_cols(ext=False, nehpfi=False):
    return FULL + CREEP + (PHASE + CIRC if ext else []) + (NH_COLS if nehpfi else [])


@dataclass
class DS:
    name: str
    kind: str                                  # "entity" or "stream"
    rows: pd.DataFrame                         # agnostic columns + label (+ client_id, t for entity)
    clients: pd.DataFrame = None
    val: pd.DataFrame = None                   # stream: normal stream used for calibration
    tests: dict = field(default_factory=dict)  # stream: name -> features with 'attack'


# ------------------------------------------------------------------------------ dataset builders
def assign_splits(clients, seed):
    c = clients.copy()
    te = train_test_split(c.client_id.to_numpy(), test_size=0.3, random_state=seed, stratify=c.is_attack.to_numpy())[1]
    return _split(c, te, seed)


def entity_dataset(name, sessions, clients, dom, ext=False, nehpfi=False, seed=0, shrink=False):
    if "split" not in clients.columns:
        clients = assign_splits(clients, seed)
    if shrink:
        from .cert_run import _features
        feats = _features(sessions, dom, ext, False, True)
    else:
        feats = domain_features(sessions, clients, dom, ext=ext)
    if nehpfi:
        tr = clients.loc[(clients.split == "train") & (~clients.is_attack), "client_id"].to_numpy()
        feats = feats.join(NEHPFIRef().fit_transform(feats, ["z_" + d for d in dom.dims], "client_id", tr))
    feats = feats.assign(label=label_active(feats, clients).to_numpy())
    return DS(name, "entity", feats, clients=clients)


def sim_dataset(name, n_clients, seed, ext=False, nehpfi=False):
    dom = DOMAINS[name]
    sessions, clients, _, _ = build_benchmark(n_clients, 0.05, seed, dom)
    return entity_dataset(f"sim:{name}", sessions, clients, dom, ext, nehpfi, seed)


def _steps_stream(chan_df, names, baseline, ext):
    """Same drift engine, but time counted in WINDOWS (1 window = 1 time unit, like ~1 session per day in the
    entity datasets) with the engine's default time constants, so velocity / energy / creep are comparable across
    datasets. The real minutes are put back in column 't' afterwards for false-alarms-per-day accounting."""
    from .state import ClientState
    st = ClientState(names, action_idx=(), baseline=baseline, ext=ext)
    Y, rows = chan_df[names].to_numpy(), []
    for i in range(len(Y)):
        f = st.update(float(i), Y[i])
        if f is not None:
            rows.append(f)
    feats = pd.DataFrame(rows)
    feats["t"] = chan_df["t"].to_numpy()[: len(feats)]
    feats["attack"] = chan_df["attack"].to_numpy()[: len(feats)]
    return feats


def hai_dataset(data_dir, window=10.0, max_rows=None, ext=False, nehpfi=False, log=print, align=True):
    train_files, test_files = find_files(data_dir)
    secs, sens, att = read_hai(train_files[0], max_rows)
    normal = fit_normal(sens)
    groups = sensor_groups(normal["cols"])
    base_df, names = to_channels(secs, sens, att, normal, groups, window)
    baseline = make_baseline(base_df, names)
    if len(train_files) > 1:
        v_secs, v_sens, v_att = read_hai(train_files[1], max_rows)
        val_df, _ = to_channels(v_secs, v_sens, v_att, normal, groups, window)
    else:
        half = len(base_df) // 2
        val_df, base_df = base_df.iloc[half:].reset_index(drop=True), base_df.iloc[:half]
        baseline = make_baseline(base_df, names)
    sf = (lambda df: _steps_stream(df, names, baseline, ext)) if align else \
         (lambda df: stream_features(df, names, baseline, ext=ext))
    val = sf(val_df)
    tests = {}
    for tf in test_files:
        ts, tsens, tatt = read_hai(tf, max_rows)
        tdf, _ = to_channels(ts, tsens, tatt, normal, groups, window)
        tests[os.path.basename(tf)] = sf(tdf)
    if nehpfi:
        ref, zc = NEHPFIRef(), ["z_" + n for n in names]
        val = val.join(ref.fit_transform(val, zc, None, None))
        tests = {k: f.join(ref.transform(f)) for k, f in tests.items()}
    val = val.assign(label=0)
    tests = {k: f.assign(label=f["attack"].to_numpy()) for k, f in tests.items()}
    rows = pd.concat([val] + list(tests.values()), ignore_index=True)
    log(f"[hai] {len(names)} subsystem channels, {len(val)} normal windows, "
        f"{sum(len(f) for f in tests.values())} test windows in {len(tests)} file(s)")
    return DS("hai", "stream", rows, val=val, tests=tests)


# ------------------------------------------------------------------------------ training pool
def _pool(sources, cols, cap, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for ds in sources:
        df = ds.rows
        pos, neg = df[df.label == 1], df[df.label == 0]
        npos = min(len(pos), cap // 2)
        nneg = min(len(neg), cap - npos)
        parts.append(pd.concat([pos.sample(npos, random_state=int(rng.integers(1 << 30))),
                                neg.sample(nneg, random_state=int(rng.integers(1 << 30)))]))
    return pd.concat(parts, ignore_index=True)


def _fit(train, cols, seed):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=24, random_state=seed)
    return m.fit(train[cols], train["label"].astype(int))


def _smooth(p, ids=None, k=3):
    s = pd.Series(p)
    return (s.groupby(ids).transform(lambda x: x.rolling(k, min_periods=1).mean())
            if ids is not None else s.rolling(k, min_periods=1).mean()).to_numpy()


# ------------------------------------------------------------------------------ evaluation per target
def _eval_entity(ds, gbm, cols, fpr):
    f = ds.rows
    p = pd.Series(_smooth(gbm.predict_proba(f[cols])[:, 1], f["client_id"].to_numpy()), index=f.index)
    return _entity_summary(ds, p, fpr)


def _entity_summary(ds, score, fpr):
    r = pd.DataFrame(_eval(ds.rows, ds.clients, score, fpr, 0, "x"))
    ins, ben = r[r.is_attack], r[~r.is_attack]
    return dict(auc=roc_auc_score(r.is_attack, r.max_score) if r.is_attack.nunique() == 2 else np.nan,
                insiders=len(ins), flagged_insiders=int(ins.flagged.sum()), benign=len(ben),
                flagged_benign=int(ben.flagged.sum()), detected_in_window=int(ins.detected.sum()))


def _eval_hai(ds, gbm, cols, per_day, grace=30.0):
    pv = _smooth(gbm.predict_proba(ds.val[cols])[:, 1])
    thr = calibrate(pv, ds.val["t"].to_numpy(), per_day)
    caught = n = 0
    delays, fas = [], []
    for f in ds.tests.values():
        p = _smooth(gbm.predict_proba(f[cols])[:, 1])
        eps, fa, _ = evaluate_stream(p, f["t"].to_numpy(), f["attack"].to_numpy(), thr, grace=grace)
        n += len(eps)
        caught += sum(e["caught"] for e in eps)
        delays += [e["delay_min"] for e in eps if e["caught"]]
        fas.append(fa)
    return dict(episodes=n, caught=caught, median_delay_min=float(np.median(delays)) if delays else np.nan,
                false_alerts_per_day=float(np.mean(fas)))


def _hai_baseline(ds, per_day, grace=30.0):
    thr = calibrate(ds.val["ewma_d"].to_numpy(), ds.val["t"].to_numpy(), per_day)
    caught = n = 0
    for f in ds.tests.values():
        eps, _, _ = evaluate_stream(f["ewma_d"].to_numpy(), f["t"].to_numpy(), f["attack"].to_numpy(), thr, grace=grace)
        n += len(eps)
        caught += sum(e["caught"] for e in eps)
    return caught, n


def lodo(datasets, ext=False, nehpfi=False, fpr=0.05, per_day=2.0, cap=120_000, seed=7, log=print):
    cols = agnostic_cols(ext, nehpfi)
    out = []
    for target in datasets:
        sources = [d for d in datasets if d.name != target.name]
        row = dict(target=target.name, sources=", ".join(d.name for d in sources))
        if sources:
            g = _fit(_pool(sources, cols, cap, seed), cols, seed)
            res = _eval_hai(target, g, cols, per_day) if target.kind == "stream" else _eval_entity(target, g, cols, fpr)
            row.update({f"lodo_{k}": v for k, v in res.items()})
        if target.kind == "entity":                                        # references
            tr = target.rows[target.rows.client_id.isin(target.clients.loc[target.clients.split == "train", "client_id"])]
            gi = _fit(_pool([DS(target.name, "entity", tr)], cols, cap, seed), cols, seed)
            row.update({f"own_{k}": v for k, v in _eval_entity(target, gi, cols, fpr).items()
                        if k in ("auc", "flagged_insiders", "flagged_benign")})
            row["ewma_auc"] = _entity_summary(target, target.rows["ewma_d"], fpr)["auc"]
        else:
            c, n = _hai_baseline(target, per_day)
            row.update(ewma_caught=c, ewma_episodes=n)
        log(f"[bench] target {target.name}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                                           for k, v in row.items() if k not in ("target", "sources")))
        out.append(row)
    return pd.DataFrame(out)


def write_report(res, out_dir, ext, nehpfi, fpr, per_day):
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(os.path.join(out_dir, "bench_summary.csv"), index=False)
    L = ["# Leave-one-dataset-out benchmark", "",
         f"Features: kinematic drift{' + circulation/phase-field' if ext else ''}{' + NEHPFI' if nehpfi else ''}. "
         f"Thresholds from each target's own normal data ({fpr:.0%} of normal people, or {per_day:g} false alerts/day).", "",
         "| target | trained on | transfer: AUC (flagged insiders / normal) | trained on its own data: AUC | label-free EWMA(distance) AUC |",
         "|---|---|---|---|---|"]
    for _, r in res.iterrows():
        if r.target == "hai":
            L.append(f"| hai | {r.sources} | caught {int(r.get('lodo_caught', 0))}/{int(r.get('lodo_episodes', 0))} episodes, "
                     f"{r.get('lodo_false_alerts_per_day', np.nan):.2f} false/day | n/a | caught {int(r.ewma_caught)}/{int(r.ewma_episodes)} |")
        else:
            L.append(f"| {r.target} | {r.sources} | {r.lodo_auc:.3f} ({int(r.lodo_flagged_insiders)}/{int(r.lodo_insiders)} / "
                     f"{int(r.lodo_flagged_benign)}/{int(r.lodo_benign)}) | {r.own_auc:.3f} | {r.ewma_auc:.3f} |")
    L += ["", "Reading it: transfer AUC close to the own-data AUC means drift learned elsewhere carries over; transfer AUC near "
          "the label-free baseline means the pooled model learned nothing the simple distance score did not already know.",
          "Simulated datasets are written by this program, so they test mechanics, not reality."]
    open(os.path.join(out_dir, "bench_report.md"), "w", encoding="utf-8").write("\n".join(L))
