"""NEHPFI x KAGS wired into the CERT pipeline (cross-validation, saved model, batch scoring)."""
import numpy as np
import pytest

from kags_drift.cert_data import make_sample
from kags_drift.cert_lake import ensure_gold
from kags_drift.cert_run import _train, cross_validate, make_domain, score_frame, summarize
from kags_drift.engine import DriftEngine

QUIET = lambda *_: None


def _gold(tmp_path, seed, users=60, days=170):
    make_sample(str(tmp_path), n_users=users, n_days=days, seed=seed, hard=False)
    return ensure_gold(str(tmp_path), rebuild=True, min_days=40, log=QUIET)


def test_cv_with_nehpfi_adds_detectors_and_ablations(tmp_path):
    s, c, _ = _gold(tmp_path, 7)
    res = cross_validate(s, c, make_domain(), folds=3, fpr=0.1, seed=3, nehpfi=True, log=QUIET)
    names = set(res.detector)
    assert {"NEHPFI zero-day (label-free)", "GBM + NEHPFI (KAGS x NEHPFI)",
            "Interference ensemble (GBM+NEHPFI x zero-day)", "Plain mean (GBM+NEHPFI, zero-day)",
            "Plain max (GBM+NEHPFI, zero-day)"} <= names
    summ = summarize(res).set_index("detector")
    assert np.isfinite(summ.auc_mean).all()
    assert summ.loc["NEHPFI zero-day (label-free)", "auc_mean"] > 0.8        # label-free branch finds the insiders


def test_final_nehpfi_model_scores_in_batch_but_not_live(tmp_path):
    s, c, meta = _gold(tmp_path, 8, users=50, days=150)
    art = _train(s, c, make_domain(), 3, 0.1, False, False, meta, nehpfi=True)
    assert art["ensemble"] and art["nehpfi_ref"] is not None
    per, thr = score_frame(art, s, c)
    assert len(per) == len(c) and np.isfinite(per.max_risk).all()
    with pytest.raises(ValueError):
        DriftEngine(art)                                                     # NEHPFI is batch-only
