"""CERT lake (bronze -> silver -> gold), runner and cross-check, on small CERT-format stand-ins
(the real dataset is far too big for CI)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from kags_drift.cert_data import DIMS, load_answers, make_sample, pick_release
from kags_drift.cert_lake import clean_events, ensure_gold
from kags_drift.cert_run import PRIMARY, _split, cross_check, cross_validate, make_domain, summarize

QUIET = lambda *_: None


def test_lake_builds_gold_with_labels(tmp_path):
    make_sample(str(tmp_path), n_users=40, n_days=150, seed=1, hard=False)
    s, c, meta = ensure_gold(str(tmp_path), rebuild=True, min_days=40, log=QUIET)
    assert list(s.columns) == ["client_id", "t"] + DIMS and meta["dims"] == DIMS
    assert len(c) == 40 and c.is_attack.sum() >= 4
    assert np.isfinite(s[DIMS].to_numpy()).all()
    ins = c[c.is_attack]
    assert (ins.cashout > ins.onset).all() and (ins.onset >= 0).all()
    q = json.load(open(next(os.path.join(dp, "quality.json") for dp, _, fn in os.walk(tmp_path) if "quality.json" in fn)))
    assert q["nan_cells"] == 0 and q["time_sorted"] and q["insiders_matched"] == len(ins)


def test_second_call_reuses_gold(tmp_path):
    make_sample(str(tmp_path), n_users=30, n_days=120, seed=2, hard=False)
    ensure_gold(str(tmp_path), rebuild=True, min_days=40, log=QUIET)
    msgs = []
    ensure_gold(str(tmp_path), log=msgs.append)
    assert any("existing gold" in m for m in msgs)


def test_silver_cleaning_counts_every_problem(tmp_path):
    make_sample(str(tmp_path), n_users=30, n_days=120, seed=3, hard=False)
    p = tmp_path / "logon.csv"
    lines = p.read_text().rstrip("\n").split("\n") + [
        "{B1},not-a-date,AXY9999,PC-1,Logon",
        "{B2},01/05/2010 09:00:00,,PC-1,Logon",
        "{B3},01/05/2010 09:00:00,dtaa/axy1000 ,PC-1,Logon",
        "{B3},01/05/2010 09:00:00,dtaa/axy1000 ,PC-1,Logon",
        "{B4},01/05/1970 09:00:00,AXY1000,PC-1,Logon",
        "{B5},01/05/2010 09:00:00,AXY1000,PC-1,Reboot"]
    p.write_text("\n".join(lines) + "\n")
    ensure_gold(str(tmp_path), rebuild=True, min_days=40, log=QUIET)
    rep = json.load(open(next(os.path.join(dp, "cleaning_report.json") for dp, _, fn in os.walk(tmp_path)
                              if "cleaning_report.json" in fn)))["logon"]
    assert (rep["duplicate_id"], rep["bad_date"], rep["blank_user"], rep["date_out_of_range"],
            rep["unknown_activity"]) == (1, 1, 1, 1, 1)
    assert rep["user_normalized"] >= 1 and rep["rows_in"] - rep["rows_kept"] == 5


def test_clean_events_normalizes_user_names():
    raw = pd.DataFrame({"id": ["a", "b"], "date": ["01/05/2010 09:00:00"] * 2, "user": ["DTAA/abc0001", " ABC0001"],
                        "pc": ["PC-1", "PC-1"], "activity": ["Logon", "logon"]})
    ev, c = clean_events("logon", raw)
    assert set(ev.user) == {"ABC0001"} and c["rows_kept"] == 2


def test_release_selection_and_answers_filter(tmp_path):
    for rel in ("r4.2", "r6.2"):
        make_sample(str(tmp_path / rel), n_users=12, n_days=135, seed=4, hard=False)
    with pytest.raises(SystemExit):
        pick_release(str(tmp_path))                                   # refuses to guess
    base, kinds, label = pick_release(str(tmp_path), "r4.2")
    assert label == "r4.2" and base.endswith("r4.2") and {"logon", "http"} <= set(kinds)
    pd.DataFrame([dict(dataset="4.2", scenario=1, details="x", user="AAA0001", start="01/05/2010 08:00:00", end="01/09/2010 08:00:00"),
                  dict(dataset="6.2", scenario=2, details="y", user="BBB0002", start="02/05/2010 08:00:00", end="02/09/2010 08:00:00")]
                 ).to_csv(tmp_path / "insiders.csv", index=False)
    a = load_answers(str(tmp_path), "r4.2")
    assert list(a.user) == ["AAA0001"]


def test_answers_fallback_from_detail_files(tmp_path):
    d = tmp_path / "answers" / "r4.2-1"
    d.mkdir(parents=True)
    (d / "r4.2-1-ABC0001.csv").write_text(
        "logon,{x},01/05/2010 08:00:00,ABC0001,PC-1,Logon\ndevice,{y},01/09/2010 20:30:00,ABC0001,PC-1,Connect\n")
    a = load_answers(str(tmp_path), "r4.2")
    assert a.user[0] == "ABC0001" and a.scenario[0] == 1 and a.start[0] < a.end[0]


def test_cross_validation_runs_and_beats_chance(tmp_path):
    make_sample(str(tmp_path), n_users=60, n_days=170, seed=3, hard=False)
    s, c, _ = ensure_gold(str(tmp_path), rebuild=True, min_days=40, log=QUIET)
    res = cross_validate(s, c, make_domain(), folds=3, fpr=0.1, seed=3, log=QUIET)
    summ = summarize(res).set_index("detector")
    assert summ.loc[PRIMARY, "insiders"] + summ.loc[PRIMARY, "benign"] == len(c)   # everyone tested once
    assert summ.loc[PRIMARY, "auc_mean"] > 0.8


def test_cross_check_runs_both_directions(tmp_path):
    out = []
    for i, seed in enumerate((5, 6)):
        d = tmp_path / f"d{i}"
        make_sample(str(d), n_users=45, n_days=150, seed=seed, hard=False)
        out.append(ensure_gold(str(d), rebuild=True, min_days=40, log=QUIET))
    res = cross_check(out[0], out[1], str(tmp_path / "x"), fpr=0.1, seed=5, skip_ref=True, log=QUIET)
    assert list(res.train) == ["real (CERT)", "synthetic"] and np.isfinite(res.auc).all()
    assert (tmp_path / "x" / "xcheck_report.md").exists()
