"""Train, calibrate, save and load the alert model (gradient boosting on drift kinematics)."""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
import sklearn

from .detectors import fit_gbm, fit_ensemble
from .features import build_features, cohort_baseline
from .simulate import DOMAINS, RETAIL, SIGNALS
from .state import FULL, FULL_V2, FULL_V3, NOSIG_V3

ARTIFACT_VERSION = 3
_SUPPORTED = {1, 2, 3}


def train_model(sessions, clients, fpr=0.05, seed=0, smooth_k=3, cols=None, dims=None, trained_on=None,
                domain=RETAIL, use_signals=True, extended=False, robust_baseline=False,
                nehpfi=False, ensemble=False, sd_shrink=False):
    """Fit on train clients; calibrate the alert threshold on validation non-attack clients so that
    about ``fpr`` of them raise at least one alert over the monitored period.

    domain: a Domain (or its name). Retail uses the v2 feature set (precursors + creep guard);
    other domains use the legacy kinematic set plus the creep guard unless ``cols`` is given.

    use_signals=False trains a signal-free model for deployments with no precursor telemetry. A model
    trained WITH signals loses power when they are not supplied at scoring time, so match the two.
    
    ensemble=True uses an ensemble of multiple models (HGB, RF, LR, DT, GBC) for better accuracy."""
    dom = DOMAINS[domain] if isinstance(domain, str) else domain
    dims = list(dims or dom.dims)
    signals = [c for c in SIGNALS if c in sessions.columns] if (dom.signals and use_signals) else []
    baseline = cohort_baseline(sessions, clients, dims, signals) if dom.cohort else None
    if extended:
        default_cols = FULL_V3 if signals else NOSIG_V3
    else:
        default_cols = FULL_V2 if signals else FULL + ["creep", "creep_rate", "d_adapt"]
    cols = list(cols or default_cols)
    sd_prior = None
    if sd_shrink:
        from .features import warmup_sd_prior
        sd_prior = warmup_sd_prior(sessions, dims, dom.base_days)
    feats = build_features(sessions, dims=dims, action_idx=dom.action_idx, base_days=dom.base_days,
                           baseline=baseline, signal_cols=signals, ext=extended,
                           robust_baseline=robust_baseline, sd_prior=sd_prior)
    ref = None
    if nehpfi:                                    # NEHPFI reference fitted on TRAIN-split normal entities only
        from .nehpfi import NH_COLS, NEHPFIRef
        tr_ids = clients.loc[(clients.split == "train") & (~clients.is_attack), "client_id"].to_numpy()
        ref = NEHPFIRef()
        feats = feats.join(ref.fit_transform(feats, ["z_" + d for d in dims], "client_id", tr_ids))
        cols = cols + [c for c in NH_COLS if c not in cols]
    
    # Use ensemble or single GBM
    if ensemble:
        gbm = fit_ensemble(feats, clients, cols, seed)
    else:
        gbm = fit_gbm(feats, clients, cols, seed)
    
    p = pd.Series(gbm.predict_proba(feats[cols])[:, 1], index=feats.index)
    sm = p.groupby(feats["client_id"]).transform(lambda s: s.rolling(smooth_k, min_periods=1).mean())
    if ensemble and ref is not None:              # label-free zero-day branch interferes with the supervised one
        from .nehpfi import ensemble_score
        sm = pd.Series(ensemble_score(sm.to_numpy(), feats["nh_zd_p"].to_numpy()), index=feats.index)
    mx = sm.groupby(feats["client_id"]).max()
    cm = clients.set_index("client_id")
    val_ids = cm.index[(cm.split == "val") & (~cm.is_attack)]
    thr = float(np.quantile(mx.loc[val_ids], 1 - fpr))
    return {
        "artifact_version": ARTIFACT_VERSION, "model": gbm, "cols": cols, "dims": dims,
        "domain": dom.name, "signals": signals, "baseline": baseline,
        "action_idx": list(dom.action_idx), "base_days": dom.base_days, "smooth_k": smooth_k,
        "threshold": thr, "fpr": fpr, "ext": bool(extended), "robust_baseline": bool(robust_baseline), "nehpfi_ref": ref, "sd_prior": None if sd_prior is None else [float(x) for x in sd_prior],
        "ensemble": bool(ensemble and ref is not None), "trained_on": trained_on or {},
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
    }


def save_artifact(path, artifact):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    joblib.dump(artifact, path, compress=3)


def load_artifact(path):
    """SECURITY: joblib uses pickle. Only load artifacts you trained yourself or fully trust."""
    art = joblib.load(path)
    if art.get("artifact_version") not in _SUPPORTED:
        raise ValueError(f"unsupported artifact version {art.get('artifact_version')}")
    art.setdefault("domain", "retail")           # v1 artifacts predate domains, signals and baselines
    art.setdefault("signals", [])
    art.setdefault("baseline", None)
    art.setdefault("ext", False)                  # v3 features / trimmed baseline are opt-in
    art.setdefault("robust_baseline", False)
    art.setdefault("nehpfi_ref", None)            # NEHPFI features are batch-only (see docs/NEHPFI.md)
    art.setdefault("ensemble", False)
    art.setdefault("sd_prior", None)
    return art
