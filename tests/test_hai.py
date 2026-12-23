import os
import tempfile

import numpy as np
import pandas as pd

from kags_drift.hai import episodes, fit_normal, read_hai, run_hai, sensor_groups

COLS = ["P1_A", "P1_B", "P2_A", "P2_On", "P3_A", "P4_A", "P4_B"]


def _make(n, attacks, seed):
    rng = np.random.default_rng(seed)
    X = {c: 50 + 5 * np.cumsum(rng.normal(0, 0.05, n)) * 0 + rng.normal(0, 1, n) for c in COLS}
    att = np.zeros(n, int)
    for s, d, grp in attacks:
        att[s:s + d] = 1
        ramp = np.clip((np.arange(n) - s) / 120.0, 0, 1) * (np.arange(n) < s + d)
        for c in COLS:
            if c.startswith(grp):
                X[c] = X[c] + 6.0 * ramp
    df = pd.DataFrame(X)
    df["P2_On"] = 1.0                                           # a constant sensor, must be dropped
    df.insert(0, "time", pd.date_range("2019-10-29 11:00:00", periods=n, freq="s").strftime("%Y-%m-%d %H:%M:%S"))
    df["attack"], df["attack_P1"], df["attack_P2"], df["attack_P3"] = att, 0, 0, 0
    return df


def _folder():
    d = tempfile.mkdtemp()
    _make(20000, [], 1).to_csv(os.path.join(d, "train1.csv"), sep=";", index=False)
    _make(20000, [], 2).to_csv(os.path.join(d, "train2.csv"), sep=";", index=False)
    _make(20000, [(6000, 900, "P1"), (13000, 900, "P3")], 3).to_csv(os.path.join(d, "test1.csv"), sep=";", index=False)
    return d


def test_read_hai_semicolon_file_and_labels():
    d = _folder()
    secs, sens, att = read_hai(os.path.join(d, "test1.csv"))
    assert len(secs) == 20000 and secs[1] - secs[0] == 1.0
    assert att.sum() == 1800 and "attack" not in sens.columns and "time" not in sens.columns
    norm = fit_normal(sens)
    assert "P2_On" not in norm["cols"]                           # constant sensor dropped
    g = sensor_groups(norm["cols"])
    assert set(g) == {"P1", "P2", "P3", "P4"} or set(g) == {"P1", "P3", "P4"} or len(g) >= 3


def test_episodes_merge_and_split():
    t = np.arange(100.0)
    a = np.zeros(100, int)
    a[10:20] = 1
    a[21:25] = 1
    a[60:70] = 1
    assert episodes(t, a, merge_gap=2.0) == [(10.0, 24.0), (60.0, 69.0)]


def test_pipeline_runs_and_catches_obvious_attacks():
    d = _folder()
    out = os.path.join(d, "out")
    summary, res, thr = run_hai(d, window=10.0, alerts_per_day=2.0, out_dir=out, log=lambda *_: None)
    assert set(summary.columns) >= {"detector", "attack_episodes", "caught", "median_delay_min"}
    assert (summary.attack_episodes == 2).all()
    best = summary.set_index("detector").loc["distance (3-window mean)"]
    assert best.caught == 2
    assert os.path.exists(os.path.join(out, "hai_summary.csv"))
