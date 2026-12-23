"""Leave-one-dataset-out benchmark across entity datasets (CERT stand-in, simulators) and a HAI stream."""
import numpy as np

from kags_drift.cert_data import make_sample
from kags_drift.cert_lake import ensure_gold
from kags_drift.cert_run import make_domain
from kags_drift.universal import agnostic_cols, entity_dataset, hai_dataset, lodo, sim_dataset
from test_hai import _folder

QUIET = lambda *_: None


def test_lodo_runs_across_four_kinds_of_data(tmp_path):
    make_sample(str(tmp_path), n_users=60, n_days=170, seed=2, hard=False)
    s, c, meta = ensure_gold(str(tmp_path), rebuild=True, min_days=40, log=QUIET)
    ds = [sim_dataset("retail", 100, 3), sim_dataset("pair3", 100, 3),
          entity_dataset("cert", s, c, make_domain(meta["dims"]), seed=3), hai_dataset(_folder(), log=QUIET)]
    res = lodo(ds, fpr=0.1, cap=15000, log=QUIET).set_index("target")
    assert list(res.index) == ["sim:retail", "sim:pair3", "cert", "hai"]
    for name in ("sim:retail", "sim:pair3", "cert"):
        assert np.isfinite(res.loc[name, "lodo_auc"]) and np.isfinite(res.loc[name, "own_auc"])
    assert res.loc["hai", "lodo_episodes"] == 2 and res.loc["hai", "ewma_episodes"] == 2


def test_hai_alignment_keeps_real_minutes():
    ds = hai_dataset(_folder(), log=QUIET)
    f = next(iter(ds.tests.values()))
    assert f["t"].iloc[-1] > 300                      # minutes (2000 windows x 10 s = 333 min), not step counts / days
    assert set(agnostic_cols()) <= set(f.columns)     # same drift columns as the entity datasets
