"""
Extra prediction heads on the same drift features: how soon will the money leave, and what kind of attacker is this?

Time-to-event prediction is established (survival models for fraud and for CERT insiders), so this is an output of
the model, not a novelty claim. The attack-type head includes an 'evasive' class, which is the hugging attacker.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .detectors import label_active


def _active_rows(feats, clients, split):
    ids = clients.loc[(clients.split == split) & clients.is_attack, "client_id"]
    f = feats[feats.client_id.isin(ids)]
    m = label_active(f, clients).to_numpy() == 1
    return f[m]


def fit_urgency(feats, clients, cols, seed=0, cap=60.0):
    f = _active_rows(feats, clients, "train")
    cm = clients.set_index("client_id")
    y = np.log1p(np.minimum(cm.loc[f.client_id, "cashout"].to_numpy() - f["t"].to_numpy(), cap).clip(min=0))
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=4, random_state=seed).fit(f[cols], y)


def urgency_report(model, feats, clients, cols, cap=60.0):
    f = _active_rows(feats, clients, "test")
    cm = clients.set_index("client_id")
    true = np.minimum(cm.loc[f.client_id, "cashout"].to_numpy() - f["t"].to_numpy(), cap).clip(min=0)
    pred = np.expm1(model.predict(f[cols])).clip(min=0)
    base = np.full_like(true, np.median(true))
    rho = spearmanr(pred, true)[0] if len(f) > 3 else float("nan")
    return dict(sessions=len(f), mae_days=float(np.abs(pred - true).mean()), mae_days_constant_guess=float(np.abs(base - true).mean()),
                spearman=float(rho))


def fit_type_head(feats, clients, cols, seed=0):
    f = _active_rows(feats, clients, "train")
    cm = clients.set_index("client_id")
    y = cm.loc[f.client_id, "episode"].to_numpy()
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.07, max_depth=4, random_state=seed).fit(f[cols], y)


def type_report(model, feats, clients, cols):
    f = _active_rows(feats, clients, "test")
    cm = clients.set_index("client_id")
    pred = pd.Series(model.predict(f[cols]), index=f.index)
    true = cm.loc[f.client_id, "episode"].to_numpy()
    per_entity = pd.DataFrame(dict(cid=f.client_id.to_numpy(), pred=pred.to_numpy(), true=true)).groupby("cid").agg(
        pred=("pred", lambda s: s.value_counts().idxmax()), true=("true", "first"))
    return dict(session_accuracy=float((pred.to_numpy() == true).mean()),
                entity_accuracy=float((per_entity.pred == per_entity.true).mean()), entities=len(per_entity),
                majority_class_accuracy=float(pd.Series(true).value_counts(normalize=True).iloc[0]))
