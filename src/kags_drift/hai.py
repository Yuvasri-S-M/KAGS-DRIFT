"""
Drift kinematics on the HAI industrial-control-system dataset (real data with labelled attacks).

How it works, in plain steps:
  1. Read the normal (train) and attack (test) CSV files. HAI files use ';' between values and have one
     row per second, a time column, sensor columns named like P1_B2004, and attack label columns.
  2. Learn what "normal" looks like for every sensor from the first train file.
  3. Average each short window (default 10 s), compare each sensor with its normal, and combine the
     sensors of each subsystem (P1, P2, P3, P4...) into one number: how far that subsystem is from normal.
  4. Feed those few numbers through the same drift engine used for the bank demo (distance, velocity,
     acceleration, drift energy, ...).
  5. Pick each detector's alarm threshold on a SECOND normal file so that it raises about N false alarms
     per day, then count how many attack episodes in the test files it catches and how fast.

Nothing here uses the attack labels to set thresholds; labels are only used to score the result.
False alarms are counted on test data away from attacks: the minutes during an attack and for
`grace_min` minutes afterwards (the plant needs time to settle) are left out.
Time is expressed in minutes inside the engine.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

from .state import ClientState

TAUS = dict(tau_ewma=5.0, tau_dim=10.0, tau_fast=2.0, tau_E=30.0, tau_pk=20.0, tau_shadow=60.0)
SCORES = {                                   # name -> (column in the feature table, description)
    "distance (3-window mean)": "d3",
    "EWMA of distance": "ewma_d",
    "worst subsystem": "zmax",
    "smoothed level (Kalman)": "L",
    "velocity z": "Vz",
    "acceleration z": "Az",
    "drift energy": "E",
    "baseline creep": "creep",
}


# ----------------------------------------------------------------------------- reading
def read_hai(path, max_rows=None):
    """Read one HAI csv (any of the versions): returns (time in seconds from start, sensors DataFrame, attack 0/1)."""
    probe = pd.read_csv(path, sep=";", nrows=2)
    sep = ";" if probe.shape[1] > 1 else ","               # HAI 20.07 uses ';', some versions use ','
    df = pd.read_csv(path, sep=sep, nrows=max_rows)
    df.columns = [str(c).strip() for c in df.columns]
    tcol = df.columns[0]
    ts = pd.to_datetime(df[tcol], errors="coerce")
    ok = ts.notna().to_numpy()
    df, ts = df.loc[ok].reset_index(drop=True), ts[ok].reset_index(drop=True)
    secs = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()
    att_cols = [c for c in df.columns[1:] if c.lower().startswith("attack") or c.lower() in ("label", "labels")]
    if att_cols:
        attack = (df[att_cols].apply(pd.to_numeric, errors="coerce").fillna(0).max(axis=1) > 0).astype(int).to_numpy()
    else:
        attack = np.zeros(len(df), dtype=int)
    sensors = df.drop(columns=[tcol] + att_cols).apply(pd.to_numeric, errors="coerce")
    return secs, sensors, attack


def sensor_groups(cols):
    """Group sensors by subsystem prefix (P1_xxx -> P1). Falls back to a single group."""
    groups = {}
    for i, c in enumerate(cols):
        m = re.match(r"^([A-Za-z]+\d*)[_\-]", c)
        groups.setdefault(m.group(1) if m else "all", []).append(i)
    if len(groups) < 2 or any(len(v) == 0 for v in groups.values()):
        return {"all": list(range(len(cols)))}
    return groups


def fit_normal(sensors):
    """Per-sensor mean and spread of normal behaviour; constant sensors are dropped."""
    mu = sensors.mean()
    sd = sensors.std()
    keep = (sd > 1e-9) & mu.notna() & sd.notna()
    return dict(cols=list(sensors.columns[keep.to_numpy()]), mu=mu[keep].to_numpy(), sd=sd[keep].to_numpy())


# ----------------------------------------------------------------------------- windows and channels
def to_channels(secs, sensors, attack, normal, groups, window=10.0, clip=10.0):
    """Average each window, standardise by the normal statistics, and combine each subsystem into one number."""
    X = sensors[normal["cols"]].ffill().bfill().to_numpy(dtype=float)
    w = np.floor(secs / window).astype(int)
    frame = pd.DataFrame(X)
    frame["w"] = w
    mean = frame.groupby("w").mean()
    att = pd.Series(attack).groupby(w).max().reindex(mean.index).to_numpy()
    Z = np.clip((mean.to_numpy() - normal["mu"]) / normal["sd"], -clip, clip)
    names = list(groups)
    chan = np.column_stack([np.sqrt((Z[:, groups[g]] ** 2).mean(axis=1)) for g in names])
    out = pd.DataFrame(chan, columns=names)
    out.insert(0, "t", (mean.index.to_numpy() * window + window / 2) / 60.0)    # minutes
    out["attack"] = att.astype(int)
    return out, names


def make_baseline(chan_df, names):
    """Fixed baseline for the drift engine, from normal-only channel values."""
    Y = chan_df[names].to_numpy()
    mu, sd = Y.mean(0), Y.std(0) + 1e-6
    d = np.sqrt((((Y - mu) / sd) ** 2).mean(1))
    return dict(mu=mu.tolist(), sd=sd.tolist(), L0=float(d.mean()), r=float(max(d.var(), 1e-3)))


def stream_features(chan_df, names, baseline, q=3e-4, ext=False):
    """Run the drift engine over one stream of windows (strictly in time order)."""
    st = ClientState(names, action_idx=(), baseline=baseline, q=q, ext=ext, **TAUS)
    rows = []
    Y = chan_df[names].to_numpy()
    t = chan_df["t"].to_numpy()
    for i in range(len(t)):
        f = st.update(t[i], Y[i])
        if f is not None:
            rows.append(f)
    feats = pd.DataFrame(rows)
    feats["t"] = t[: len(feats)]
    feats["attack"] = chan_df["attack"].to_numpy()[: len(feats)]
    feats["d3"] = feats["d"].rolling(3, min_periods=1).mean()
    feats["zmax"] = feats[["z_" + n for n in names]].abs().max(axis=1)
    return feats


# ----------------------------------------------------------------------------- scoring detectors
def episodes(t, attack, merge_gap=2.0):
    """Contiguous attack intervals [(start, end)] in minutes. Gaps shorter than merge_gap minutes are merged."""
    idx = np.where(attack > 0)[0]
    if len(idx) == 0:
        return []
    out, s, p = [], t[idx[0]], t[idx[0]]
    for i in idx[1:]:
        if t[i] - p > merge_gap:
            out.append((s, p))
            s = t[i]
        p = t[i]
    out.append((s, p))
    return out


def alert_events(t, mask, cooldown=5.0):
    """Times of alert events: threshold crossings separated by at least `cooldown` minutes."""
    ev, last = [], -1e18
    for i in np.where(mask)[0]:
        if t[i] - last >= cooldown:
            ev.append(t[i])
            last = t[i]
    return ev


def _normal_mask(t, attack, grace):
    bad = np.zeros(len(t), dtype=bool)
    for s, e in episodes(t, attack):
        bad |= (t >= s - 1.0) & (t <= e + grace)
    return ~bad


def per_day(count, minutes):
    return count / max(minutes / 1440.0, 1e-9)


def calibrate(score, t, per_day_target, grace=5.0, warm=30):
    """Smallest threshold whose false-alert rate on normal data is at most `per_day_target` per day."""
    s, tt = score[warm:], t[warm:]
    minutes = tt[-1] - tt[0] if len(tt) > 1 else 1.0
    cands = np.unique(np.quantile(s, np.linspace(0.90, 0.99999, 400)))
    for c in cands:
        if per_day(len(alert_events(tt, s > c)), minutes) <= per_day_target:
            return float(c)
    return float(cands[-1])


def evaluate_stream(score, t, attack, thr, grace=5.0, warm=30):
    """Per attack episode: caught? how many minutes after the attack started? plus false alerts per day."""
    out = []
    for s, e in episodes(t, attack):
        hit = np.where((score > thr) & (t >= s) & (t <= e))[0]
        out.append(dict(start_min=float(s), end_min=float(e), caught=bool(len(hit)),
                        delay_min=float(t[hit[0]] - s) if len(hit) else np.nan))
    norm = _normal_mask(t, attack, grace)
    norm[:warm] = False
    tn = t[norm]
    fa = alert_events(tn, score[norm] > thr) if len(tn) else []
    minutes = float(norm.sum()) * float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    return out, per_day(len(fa), minutes), minutes / 1440.0


# ----------------------------------------------------------------------------- orchestration
def find_files(data_dir):
    pats = lambda p: sorted(glob.glob(os.path.join(data_dir, p + ".csv")) + glob.glob(os.path.join(data_dir, p + ".csv.gz")))
    train, test = pats("train*"), pats("test*")
    if not train or not test:
        raise FileNotFoundError(f"expected train*.csv and test*.csv files in {data_dir}")
    return train, test


def run_hai(data_dir, window=10.0, alerts_per_day=2.0, max_rows=None, out_dir="hai_out", log=print,
            grace_min=30.0):
    train_files, test_files = find_files(data_dir)
    log(f"Reading normal data: {os.path.basename(train_files[0])}")
    secs, sens, att = read_hai(train_files[0], max_rows)
    normal = fit_normal(sens)
    groups = sensor_groups(normal["cols"])
    log(f"  {len(normal['cols'])} sensors in {len(groups)} subsystems: {', '.join(f'{g} ({len(v)})' for g, v in groups.items())}")
    base_df, names = to_channels(secs, sens, att, normal, groups, window)
    baseline = make_baseline(base_df, names)

    if len(train_files) > 1:
        log(f"Reading validation normal data: {os.path.basename(train_files[1])}")
        v_secs, v_sens, v_att = read_hai(train_files[1], max_rows)
        val_df, _ = to_channels(v_secs, v_sens, v_att, normal, groups, window)
    else:                                                    # only one train file: use its second half
        half = len(base_df) // 2
        val_df, base_df = base_df.iloc[half:].reset_index(drop=True), base_df.iloc[:half]
        baseline = make_baseline(base_df, names)
    val_f = stream_features(val_df, names, baseline)
    log(f"  validation stream: {len(val_f)} windows ({val_f['t'].iloc[-1] / 1440.0:.2f} days)")
    thr = {n: calibrate(val_f[c].to_numpy(), val_f["t"].to_numpy(), alerts_per_day) for n, c in SCORES.items()}

    rows, streams = [], {}
    for tf in test_files:
        name = os.path.basename(tf)
        log(f"Reading attack data: {name}")
        ts, tsens, tatt = read_hai(tf, max_rows)
        tdf, _ = to_channels(ts, tsens, tatt, normal, groups, window)
        f = stream_features(tdf, names, baseline)
        streams[name] = f
        log(f"  {len(f)} windows, {len(episodes(f['t'].to_numpy(), f['attack'].to_numpy()))} attack episodes")
        for sname, col in SCORES.items():
            eps, fa_day, days = evaluate_stream(f[col].to_numpy(), f["t"].to_numpy(), f["attack"].to_numpy(), thr[sname],
                                                grace=grace_min)
            for e in eps:
                rows.append(dict(file=name, detector=sname, false_alerts_per_day=fa_day, **e))
    res = pd.DataFrame(rows)
    summary = []
    for sname in SCORES:
        r = res[res.detector == sname]
        fa = r.groupby("file")["false_alerts_per_day"].first().mean() if len(r) else np.nan
        summary.append(dict(detector=sname, attack_episodes=len(r), caught=int(r.caught.sum()),
                            caught_pct=float(100 * r.caught.mean()) if len(r) else np.nan,
                            median_delay_min=float(r.delay_min.median()) if len(r) else np.nan,
                            false_alerts_per_day_on_test=float(fa)))
    summary = pd.DataFrame(summary)
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(os.path.join(out_dir, "hai_episodes.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "hai_summary.csv"), index=False)
    try:
        _plot(streams, os.path.join(out_dir, "hai_drift.png"))
    except Exception as e:                                   # plotting is optional
        log(f"(figure skipped: {e})")
    return summary, res, thr


def _plot(streams, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    name = sorted(streams)[0]
    f = streams[name]
    fig, ax = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for a, col, lab in zip(ax, ["L", "Vz", "E"], ["smoothed distance from normal", "drift velocity (z)", "drift energy"]):
        a.plot(f["t"] / 60.0, f[col], lw=0.8)
        a.set_ylabel(lab)
        for s, e in episodes(f["t"].to_numpy(), f["attack"].to_numpy()):
            a.axvspan(s / 60.0, e / 60.0, color="red", alpha=0.18)
    ax[-1].set_xlabel("hours since the start of " + name + " (red = real attacks)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
