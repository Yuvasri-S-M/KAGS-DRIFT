"""
Channel agreement, path efficiency and drift direction, from the per-session standardized vector Z (columns z_<dim>).

m_t is the EWMA of Z (the entity's smoothed drift vector). Per session:
  agree_breadth  share of channels clearly elevated (|m| > 1)
  agree_sync     sign agreement among the elevated channels (1 = all drifting the same way)
  agree_conc     share of the squared drift carried by the single largest channel (1 = one channel only)
  path_eff_W     net displacement / path length of m over the last W sessions (1 = straight push, ~0 = wandering)
  dir_cos_att / dir_cos_ben   cosine of m with the mean attack drift direction / the mean benign-excursion
                 direction, both learned from TRAIN entities only
Whether channels moving together points to a life event or a compromise is contested in practice (vendors say
several sensitive changes at once RAISE compromise risk), so no direction is assumed: the model learns it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .detectors import label_active

CHAN = ["agree_breadth", "agree_sync", "agree_conc", "path_eff_8", "path_eff_20", "dir_cos_att", "dir_cos_ben"]


def _mvec(feats, dims, a=0.5):
    Z = np.nan_to_num(feats[["z_" + d for d in dims]].to_numpy(float))
    M = np.zeros_like(Z)
    for idx in feats.groupby("client_id").indices.values():
        m = np.zeros(Z.shape[1])
        for k, i in enumerate(idx):
            m = Z[i] if k == 0 else a * Z[i] + (1 - a) * m
            M[i] = m
    return M


def fit_prototypes(feats, clients, dims, ewma_col="ewma_d", q=0.90):
    M = _mvec(feats, dims)
    U = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    tr = clients.loc[clients.split == "train", "client_id"]
    in_tr = feats["client_id"].isin(tr).to_numpy()
    act = (label_active(feats, clients).to_numpy() == 1) & in_tr
    ben_rows = in_tr & ~feats["client_id"].isin(clients.loc[clients.is_attack, "client_id"]).to_numpy()
    hi = ben_rows & (feats[ewma_col].to_numpy() > np.quantile(feats.loc[ben_rows, ewma_col], q))
    def mean_dir(mask):
        v = U[mask].mean(0) if mask.any() else np.zeros(U.shape[1])
        return v / (np.linalg.norm(v) + 1e-9)
    return dict(att=mean_dir(act), ben=mean_dir(hi))


def channel_features(feats, dims, protos=None, a=0.5):
    M = _mvec(feats, dims, a)
    n = len(feats)
    out = {c: np.zeros(n) for c in CHAN}
    norm = np.linalg.norm(M, axis=1)
    U = M / (norm[:, None] + 1e-9)
    absM = np.abs(M)
    out["agree_breadth"] = (absM > 1.0).mean(1)
    el = absM > 0.5
    out["agree_sync"] = np.abs((np.sign(M) * el).sum(1)) / np.maximum(el.sum(1), 1)
    out["agree_conc"] = (M ** 2).max(1) / ((M ** 2).sum(1) + 1e-9)
    if protos is not None:
        out["dir_cos_att"], out["dir_cos_ben"] = U @ protos["att"], U @ protos["ben"]
    for idx in feats.groupby("client_id").indices.values():
        m = M[idx]
        step = np.r_[0.0, np.linalg.norm(np.diff(m, axis=0), axis=1)] if len(m) > 1 else np.zeros(len(m))
        cs = np.cumsum(step)
        for W, name in ((8, "path_eff_8"), (20, "path_eff_20")):
            j = np.maximum(np.arange(len(m)) - W, 0)
            net = np.linalg.norm(m - m[j], axis=1)
            path = cs - cs[j]
            out[name][idx] = np.where(path > 1e-9, np.minimum(net / np.maximum(path, 1e-9), 1.0), 1.0)
    return pd.DataFrame(out, index=feats.index)
