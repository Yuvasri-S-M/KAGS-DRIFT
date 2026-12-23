"""
Detectors, calibration and evaluation.

Every detector produces a per-session score. Thresholds are calibrated on VALIDATION clients so
that a fixed fraction of non-attack clients (benign + life events + travel + ...) raise >=1 alert over
the monitored period. Detectors are then compared on TEST clients at that same false-alarm budget.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                               RandomForestClassifier, GradientBoostingClassifier,
                               VotingClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from .simulate import DIMS
from .nehpfi import NH_COLS, interference_ensemble
from .state import CIRC, CREEP, FULL, FULL_V2, PHASE, PRECURSOR, STATIC, VELACC


class EnsembleWrapper:
    """Wrapper for ensemble of models that averages probabilities."""
    def __init__(self, models, weights):
        self.models = models
        self.weights = np.array(weights)
        self.classes_ = np.array([0, 1])
        self.estimators_ = list(models.items())
    
    def predict_proba(self, X):
        probs = np.zeros((len(X), 2))
        for (name, model), weight in zip(self.models.items(), self.weights):
            p = model.predict_proba(X)
            probs[:, 1] += weight * p[:, 1]
            probs[:, 0] += weight * p[:, 0]
        probs /= self.weights.sum()
        return probs
    
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def _trail_mean(feats, col, k=3):
    return feats.groupby("client_id")[col].transform(lambda s: s.rolling(k, min_periods=1).mean())


def label_active(feats, clients):
    cm = clients.set_index("client_id")
    on = feats["client_id"].map(cm["onset"])
    co = feats["client_id"].map(cm["cashout"])
    return ((feats["t"] >= on) & (feats["t"] <= co)).fillna(False).astype(int)


def label_imminent(feats, clients, window=5.0):
    """1 in the ``window`` days BEFORE a takeover starts: the target of attack *prediction*."""
    cm = clients.set_index("client_id")
    on = feats["client_id"].map(cm["onset"])
    return ((feats["t"] >= on - window) & (feats["t"] < on)).fillna(False).astype(int)


def score_cusum(feats, k_off=0.25):
    out = np.zeros(len(feats))
    for _, idx in feats.groupby("client_id").indices.items():
        g = feats.iloc[idx]
        k = g["L0"].iloc[0] + k_off
        s, acc = np.zeros(len(g)), 0.0
        d = g["d"].to_numpy()
        for i in range(len(g)):
            acc = max(0.0, acc + d[i] - k)
            s[i] = acc
        out[idx] = s
    return pd.Series(out, index=feats.index)


def fit_gbm(feats, clients, cols, seed=0, target="active", window=5.0):
    tr = feats[feats["client_id"].isin(clients.loc[clients.split == "train", "client_id"])]
    y = label_active(tr, clients) if target == "active" else label_imminent(tr, clients, window)
    w = np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0)
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_depth=5,
                                       l2_regularization=1.0, random_state=seed)
    m.fit(tr[cols], y, sample_weight=w)
    return m


def fit_ensemble(feats, clients, cols, seed=0, target="active", window=5.0):
    """
    Fit an ensemble of multiple models for better accuracy.
    Includes: HistGradientBoosting, RandomForest, GradientBoosting, LogisticRegression, DecisionTree
    Uses a fast weighted average approach without slow CV calibration.
    """
    tr = feats[feats["client_id"].isin(clients.loc[clients.split == "train", "client_id"])]
    y = label_active(tr, clients) if target == "active" else label_imminent(tr, clients, window)
    w = np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0)
    
    # Base models - fit individually and store for individual predictions
    hgb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_depth=5,
        l2_regularization=1.0, random_state=seed
    )
    hgb.fit(tr[cols], y, sample_weight=w)
    
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=8, min_samples_split=5,
        min_samples_leaf=2, class_weight='balanced',
        random_state=seed, n_jobs=-1
    )
    rf.fit(tr[cols], y, sample_weight=w)
    
    gbc = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.06, max_depth=5,
        subsample=0.8, random_state=seed
    )
    gbc.fit(tr[cols], y, sample_weight=w)
    
    # Logistic Regression with scaling
    lr = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(
            class_weight='balanced', C=1.0, max_iter=500,
            random_state=seed, solver='lbfgs'
        ))
    ])
    lr.fit(tr[cols], y, clf__sample_weight=w)
    
    dt = DecisionTreeClassifier(
        max_depth=7, min_samples_split=10, min_samples_leaf=4,
        class_weight='balanced', random_state=seed
    )
    dt.fit(tr[cols], y, sample_weight=w)
    
    models = {
        'hgb': hgb,
        'rf': rf,
        'gbc': gbc,
        'lr': lr,
        'dt': dt
    }
    weights = [2.5, 2.0, 1.5, 1.5, 1.0]  # Weight HGB and RF higher
    
    return EnsembleWrapper(models, weights)


def _smoothed_proba(m, feats, cols, k=3):
    p = pd.Series(m.predict_proba(feats[cols])[:, 1], index=feats.index)
    return p.groupby(feats["client_id"]).transform(lambda s: s.rolling(k, min_periods=1).mean())


def all_scores(feats, clients, seed=0, dims=DIMS, action_idx=(3, 4), early_until=60.0, imminent_window=5.0):
    """Return (scores for the attack-stage detectors, scores for the imminent-attack predictor)."""
    z_cols = ["z_" + d for d in dims]
    scores = {}
    scores["zdist (3-session mean)"] = _trail_mean(feats, "d")
    scores["EWMA(distance)"] = feats["ewma_d"]
    scores["CUSUM(distance)"] = score_cusum(feats)
    # hand-written style rule: both key action channels unusual at once (e.g. pass-through AND turnover)
    a0, a1 = [z_cols[i] for i in action_idx[:2]]
    feats = feats.assign(rule=np.minimum(feats[a0].abs(), feats[a1].abs()))
    scores["Rule (2 action channels)"] = _trail_mean(feats, "rule")
    tr = feats[(feats["client_id"].isin(clients.loc[clients.split == "train", "client_id"]))
               & (feats["t"] < early_until)]              # early monitored sessions, before any episode
    iso = IsolationForest(n_estimators=200, random_state=seed).fit(tr[z_cols])
    feats = feats.assign(iso=-iso.decision_function(feats[z_cols]))
    scores["IsolationForest"] = _trail_mean(feats, "iso")
    
    # Extended model variants with ensemble
    models = {
        "GBM static": STATIC,
        "GBM static+vel/acc": STATIC + VELACC,
        "GBM full kinematic": FULL,
    }
    has_signals = all(c in feats.columns for c in PRECURSOR) and feats["prec_ewma"].abs().sum() > 0
    models["GBM full + creep guard"] = FULL + CREEP
    if has_signals:
        models["GBM full + precursors + creep"] = FULL_V2
    if "ph_rho" in feats.columns:                           # v3 features present (build_features(ext=True))
        scores["Circulation alone (label-free)"] = _trail_mean(feats, "circ_rel")
        scores["Phase-field radius alone (label-free)"] = _trail_mean(feats, "ph_rho_rel")
        models["GBM + phase-field (simple)"] = FULL + CREEP + PHASE
        models["GBM + circulation"] = FULL + CREEP + CIRC
        models["GBM v3 (+ phase-field + circulation)"] = FULL + CREEP + PHASE + CIRC
        if has_signals:
            models["GBM v3 + precursors"] = FULL_V2 + PHASE + CIRC
    if "nh0_int" in feats.columns:                          # NEHPFI features present
        scores["NEHPFI zero-day (label-free)"] = feats["nh_zd"]
        scores["NEHPFI coherence alone (label-free)"] = feats[["nh0_coh", "nh1_coh", "nh2_coh"]].mean(axis=1)
        scores["NEHPFI interference alone (label-free)"] = feats[["nh0_int", "nh1_int", "nh2_int"]].mean(axis=1)
        models["GBM + NEHPFI (KAGS x NEHPFI)"] = FULL + CREEP + NH_COLS
        if "ph_rho" in feats.columns:
            models["GBM v3 + NEHPFI"] = FULL + CREEP + PHASE + CIRC + NH_COLS
    
    # Train all GBM models
    for name, cols in models.items():
        scores[name] = _smoothed_proba(fit_gbm(feats, clients, cols, seed), feats, cols)
    
    # Add Ensemble models for key configurations
    ensemble_configs = {
        "Ensemble (full kinematic)": FULL,
        "Ensemble (full + creep)": FULL + CREEP,
    }
    if has_signals:
        ensemble_configs["Ensemble (full + precursors + creep)"] = FULL_V2
    if "ph_rho" in feats.columns:
        ensemble_configs["Ensemble v3 (+ phase-field + circulation)"] = FULL + CREEP + PHASE + CIRC
    if "nh0_int" in feats.columns:
        ensemble_configs["Ensemble + NEHPFI"] = FULL + CREEP + NH_COLS
        if "ph_rho" in feats.columns:
            ensemble_configs["Ensemble v3 + NEHPFI"] = FULL + CREEP + PHASE + CIRC + NH_COLS
    
    for name, cols in ensemble_configs.items():
        scores[name] = _smoothed_proba(fit_ensemble(feats, clients, cols, seed), feats, cols)
    
    if "nh_zd_p" in feats.columns:                          # supervised + label-free branches as complex amplitudes
        p1 = scores["GBM + NEHPFI (KAGS x NEHPFI)"]
        p2 = feats["nh_zd_p"]
        scores["Interference ensemble (KAGS x NEHPFI GBM + zero-day)"] = pd.Series(
            interference_ensemble(p1.to_numpy(), np.abs(2 * p1.to_numpy() - 1), p2.to_numpy(),
                                  np.abs(2 * p2.to_numpy() - 1)), index=feats.index)
    imminent = {}
    if has_signals:
        for name, cols in {"Imminent predictor (kinematics only)": FULL,
                           "Imminent predictor (+ precursors)": FULL_V2}.items():
            m = fit_gbm(feats, clients, cols, seed, target="imminent", window=imminent_window)
            imminent[name] = _smoothed_proba(m, feats, cols)
    return scores, imminent


def evaluate(scores, feats, clients, fpr=0.05):
    cm = clients.set_index("client_id")
    rows, fp_rows = [], []
    mon = np.ones(len(feats), dtype=bool)                   # feats already holds monitored sessions only
    for name, sc in scores.items():
        f = feats.loc[mon, ["client_id", "t"]].assign(score=sc[mon].to_numpy())
        mx = f.groupby("client_id")["score"].max()
        val_ids = cm.index[(cm.split == "val") & (~cm.is_attack)]
        thr = np.quantile(mx.reindex(val_ids).dropna(), 1 - fpr)
        te = cm[cm.split == "test"]
        non = te[~te.is_attack]
        mxn = mx.reindex(non.index).fillna(-np.inf)          # no monitored days -> never alarms
        fp_all = (mxn > thr).mean()
        for ep, g in non.groupby("episode"):
            fp_rows.append(dict(detector=name, episode=ep, false_alarm_rate=(mxn.loc[g.index] > thr).mean()))
        fp_rows.append(dict(detector=name, episode="ALL non-attack", false_alarm_rate=fp_all))
        for ep, g in te[te.is_attack].groupby("episode"):
            det, delay, lead = 0, [], []
            for cid, row in g.iterrows():
                w = f[(f.client_id == cid) & (f.t >= row.onset) & (f.t <= row.cashout)]
                hit = w[w.score > thr]
                if len(hit):
                    det += 1
                    delay.append(hit.t.iloc[0] - row.onset)
                    lead.append(row.cashout - hit.t.iloc[0])
            rows.append(dict(detector=name, episode=ep, n=len(g),
                             detect_before_cashout=det / len(g),
                             median_delay_days=float(np.median(delay)) if delay else np.nan,
                             median_lead_days=float(np.median(lead)) if lead else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(fp_rows)


def evaluate_imminent(scores, feats, clients, fpr=0.05, window=5.0):
    """Attack PREDICTION: alert in the ``window`` days before the takeover starts (lead measured to onset).
    Threshold calibrated like every other detector (fraction of non-attack clients ever alerted)."""
    cm = clients.set_index("client_id")
    rows = []
    for name, sc in scores.items():
        f = feats[["client_id", "t"]].assign(score=sc.to_numpy())
        mx = f.groupby("client_id")["score"].max()
        val_ids = cm.index[(cm.split == "val") & (~cm.is_attack)]
        thr = np.quantile(mx.reindex(val_ids).dropna(), 1 - fpr)
        te = cm[cm.split == "test"]
        fa = (mx.reindex(te.index[~te.is_attack]).fillna(-np.inf) > thr).mean()
        for ep, g in te[te.is_attack].groupby("episode"):
            det, lead = 0, []
            for cid, row in g.iterrows():
                w = f[(f.client_id == cid) & (f.t >= row.onset - window) & (f.t < row.onset)]
                hit = w[w.score > thr]
                if len(hit):
                    det += 1
                    lead.append(row.onset - hit.t.iloc[0])
            rows.append(dict(detector=name, episode=ep, n=len(g), warned_before_onset=det / len(g),
                             median_warning_days=float(np.median(lead)) if lead else np.nan,
                             false_alarm_rate=fa))
    return pd.DataFrame(rows)
