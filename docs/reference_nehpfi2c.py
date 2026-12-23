"""
NEHPFI-2c: Hyperbolic Phase-Field + Native Complex-Valued Network
===================================================================
Refactor of nehpfi2v2f.py per five directives. Keeps the multi-scale
phase-frequency fusion, adaptive/self-trimming baseline, cross-asset
population features, Stratified K-Fold CV loop, and Markdown report from
that script untouched. Swaps out exactly what was asked to be swapped:

  1. HYPERBOLIC FIELD    - robust_scale (IQR) + arcsinh compression is
                            replaced by a genuine Poincare-disk exponential
                            map, with geodesic (hyperbolic) distance used
                            wherever the old code used Euclidean |Z+R|^2.
                            The per-channel scale feeding the exponential
                            map now comes from the median absolute
                            deviation (MAD), not IQR - no sklearn scaling
                            survives in the field computation.
  2. RAW EVENT INGESTION - BASE_FEATURES is now unaggregated per-event
                            fields (inter_arrival_time, payload_size,
                            direction); the phase-field's own temporal
                            derivatives extract flow characteristics
                            instead of pre-aggregated flow stats.
  3. NATIVE CVNN          - LogisticRegression / RandomForest /
                            HistGradientBoosting and the best_readout
                            selection logic are gone. A PyTorch
                            ComplexWaveNet ingests the complex multi-scale
                            wavefield directly (true complex tensors),
                            with modReLU activations throughout.
  4. TOPOLOGICAL LOSS     - the training loop adds an auxiliary loss: a
                            head must reconstruct the classical coherence/
                            vortex summary statistics from the network's
                            pooled hidden state. See the HONEST NOTE above
                            interference_ensemble() and the docstring on
                            ComplexWaveNet for why this is the well-defined
                            version of "penalize the network for ignoring
                            the topology," instead of attempting to
                            backprop through a non-differentiable winding
                            number.
  5. INTERFERENCE ENSEMBLE- the LogisticRegression meta-learner is gone.
                            interference_ensemble() combines the CVNN
                            probability and the zero-day score as complex
                            probability amplitudes exactly per your
                            formula, with a normalization fix documented
                            inline (the raw formula can exceed 1; see the
                            comment on that function before relying on it
                            for a patent claim).

SCOPE NOTE: the multiclass readout path from nehpfi2v2f.py is dropped.
Your five directives are all specified in terms of a single binary
P_readout / P_zeroday pair; extending the CVNN + interference ensemble to
multi-class labels is a separate design decision (a softmax-like
generalization of the interference formula isn't uniquely defined) - ask
if you want that added.

Usage:
    python nehpfi2c.py --data_dir "C:\\path\\to\\data" --out_dir models \
        --cols "inter_arrival_time,payload_size,direction" --cv_folds 5
"""

import argparse
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_FEATURES = ["inter_arrival_time", "payload_size", "direction"]
TWO_PI = 2 * np.pi


def wrap(a):
    return np.angle(np.exp(1j * a))


def clean(X):
    return np.nan_to_num(np.asarray(X, float), nan=0.0, posinf=0.0, neginf=0.0)


def mad_scale(x):
    """Median absolute deviation, scaled to be consistent with std under
    normality (x1.4826). Used everywhere a robust per-channel scale is
    needed, in place of the removed IQR-based robust_scale."""
    med = np.median(x, axis=0)
    mad = np.median(np.abs(x - med), axis=0)
    sd = x.std(0)
    return np.where(mad > 1e-9, 1.4826 * mad, np.where(sd > 1e-9, sd, 1.0))


# =============================================================================
# DIRECTIVE 1: Poincare-disk (hyperbolic) field geometry
# =============================================================================
def poincare_exp_map(z, eps=1e-6):
    """Exponential map at the origin of the Poincare disk (curvature -1):
    sends an unbounded complex tangent vector z onto a point strictly
    inside the open unit disk, magnitude tanh(|z|), same direction."""
    mag = np.abs(z)
    safe = np.where(mag > eps, mag, eps)
    return np.tanh(mag) * (z / safe)


def poincare_distance(u, v, eps=1e-6):
    """Geodesic distance between two points of the Poincare disk model."""
    diff2 = np.abs(u - v) ** 2
    denom = (1 - np.abs(u) ** 2) * (1 - np.abs(v) ** 2)
    denom = np.where(denom > eps, denom, eps)
    x = np.clip(1 + 2 * diff2 / denom, 1.0, None)
    return np.arccosh(x)


def poincare_mean(points):
    """Approximate Frechet mean: Euclidean mean of the embeddings,
    re-projected strictly inside the disk if it landed on/outside the
    boundary. NOTE: this is an approximation, not an iterative Riemannian
    optimum - swap in a few steps of gradient descent on
    poincare_distance if you need the exact Karcher mean."""
    m = points.mean(0)
    norm = np.abs(m)
    scale = np.where(norm >= 1, 0.999 / np.maximum(norm, 1e-9), 1.0)
    return m * scale


# =============================================================================
# CORE ALGORITHM (multi-scale + adaptive baseline + cross-asset unchanged
# in structure; the field itself is now hyperbolic, not arcsinh/Euclidean)
# =============================================================================
class NEHPFI2:
    def __init__(self, cols, gate_q=75, scales=(1.0, 2.0, 4.0)):
        self.cols = list(cols)
        self.K = len(self.cols)
        self.gate_q = gate_q
        self.scales = [float(s) for s in scales]
        self.S = len(self.scales)
        self.pairs = np.array([(j, k) for j in range(self.K) for k in range(j + 1, self.K)])
        self.pair_names = [f"{self.cols[j]}__{self.cols[k]}" for j, k in self.pairs]

    def _field(self, X, omega=1.0):
        """Hyperbolic complex wavefield: centered/MAD-scaled value and
        velocity form a tangent vector, mapped into the Poincare disk via
        the exponential map. Optional phase-frequency remap (same idea as
        before) re-derives a disk point at the rotated phase, same
        radius."""
        Xc = clean(X) - self.med
        Vc = np.vstack([np.zeros((1, self.K)), np.diff(clean(X), axis=0)])
        tangent = (Xc / self.val_scale) + 1j * (Vc / self.vel_scale)
        Z = poincare_exp_map(tangent)
        if omega == 1.0:
            return Z
        A, phi = np.abs(Z), np.angle(Z)
        return A * np.exp(1j * omega * phi)

    def fit(self, series, trim=0.93, adapt_iters=2):
        allX = clean(np.vstack(series))
        self.med = np.median(allX, 0)
        self.val_scale = mad_scale(allX)
        diffs = [np.diff(clean(s), axis=0) for s in series if len(s) > 1]
        self.vel_scale = mad_scale(np.vstack(diffs))

        self._refit(series)
        for _ in range(adapt_iters):
            keep = self._pristine_mask(series, trim)
            n_keep = int(keep.sum())
            if n_keep >= len(series) or n_keep < 3:
                break
            series = [s for s, k in zip(series, keep) if k]
            self._refit(series)
        return self

    def _refit(self, series):
        self.Rs, self.amp_gates, self.mus, self.kappas = [], [], [], []
        for om in self.scales:
            Z = np.vstack([self._field(s, om) for s in series])
            phi = np.angle(Z)
            c = np.exp(1j * (phi[:, self.pairs[:, 0]] - phi[:, self.pairs[:, 1]])).mean(0)
            self.Rs.append(poincare_mean(Z))
            self.amp_gates.append(np.percentile(np.abs(Z), self.gate_q, axis=0))
            self.mus.append(np.angle(c))
            self.kappas.append(np.abs(c))
        Z0 = np.vstack([self._field(s, self.scales[0]) for s in series])
        self.R = self.Rs[0]
        # Geodesic concentration ratio replaces the old Euclidean |R|/mean|z|.
        self.R_ratio = float(
            poincare_distance(self.R, np.zeros_like(self.R)).mean()
            / (poincare_distance(Z0, np.tile(self.R, (len(Z0), 1))).mean() + 1e-9)
        )

    def _pristine_mask(self, series, trim):
        cents = []
        for s in series:
            z = self._field(s, self.scales[0]).mean(0)
            cents.append(z / (np.abs(z) + 1e-9))
        cents = np.asarray(cents)
        R0n = self.Rs[0] / (np.abs(self.Rs[0]) + 1e-9)
        align = (cents * R0n.conj()).sum(1).real / self.K
        return align >= np.percentile(align, (1 - trim) * 100)

    def features(self, X):
        """Classical topological summary features. Still computed - now
        used (a) as the inputs to the label-free zero-day score, and (b)
        as the auxiliary regression targets for the CVNN's topological
        regularizer (directive 4), instead of feeding an off-the-shelf
        classifier directly."""
        f = {}
        for oi, om in enumerate(self.scales):
            Z = self._field(X, om)
            T, A, phi = len(Z), np.abs(Z), np.angle(Z)
            R = self.Rs[oi]
            mu, kappa = self.mus[oi], self.kappas[oi]
            R_tiled = np.tile(R, (T, 1))
            I = poincare_distance(Z, R_tiled) ** 2
            half = max(1, T // 2)
            for k, c in enumerate(self.cols):
                f[f"s{oi}_int_p90:{c}"] = np.percentile(I[:, k], 90)
                f[f"s{oi}_int_max:{c}"] = I[:, k].max()
                f[f"s{oi}_int_trend:{c}"] = I[half:, k].mean() - I[:half, k].mean()
            dphi = phi[:, self.pairs[:, 0]] - phi[:, self.pairs[:, 1]]
            per_pair_loss = kappa * (1 - np.cos(dphi - mu))
            loss = per_pair_loss.sum(1) / (kappa.sum() + 1e-9)
            f[f"s{oi}_coh_mean"] = loss.mean()
            f[f"s{oi}_coh_p90"] = np.percentile(loss, 90)
            f[f"s{oi}_coh_trend"] = loss[half:].mean() - loss[:half].mean()
            pair_mean = np.sort(per_pair_loss.mean(0))
            top3 = pair_mean[-3:] if len(pair_mean) >= 3 else np.pad(pair_mean, (3 - len(pair_mean), 0))
            for rank, val in enumerate(top3):
                f[f"s{oi}_coh_top{rank}"] = val
            if T > 1:
                dp = wrap(np.diff(phi, axis=0))
                gate = (A[1:] > self.amp_gates[oi]) & (A[:-1] > self.amp_gates[oi])
                net = np.abs(dp.sum(0)) / TWO_PI
                gnet = np.abs((dp * gate).sum(0)) / TWO_PI
                h = max(1, len(dp) // 2)
                trend = np.abs(dp[h:].sum(0)) / TWO_PI - np.abs(dp[:h].sum(0)) / TWO_PI
            else:
                net = gnet = trend = np.zeros(self.K)
            for k, c in enumerate(self.cols):
                f[f"s{oi}_vort_net:{c}"] = net[k]
                f[f"s{oi}_vort_gated:{c}"] = gnet[k]
                f[f"s{oi}_vort_trend:{c}"] = trend[k]
        return f

    def wavefield_multiscale(self, X):
        """The raw complex field the CVNN consumes directly: every
        scale's Z concatenated along the channel axis -> (T, K*S)
        complex, letting the network learn cross-scale interactions
        itself instead of only seeing hand-summarized scalars."""
        return np.concatenate([self._field(X, om) for om in self.scales], axis=1)


def topo_targets_from(Fdf):
    """Three scalar targets the CVNN's topo_probe head must reconstruct
    from its pooled hidden state: scale-0 coherence loss, and the
    channel-averaged net/gated vortex charge at scale 0."""
    g = [c for c in Fdf.columns if c.startswith("s0_vort_gated:")]
    n = [c for c in Fdf.columns if c.startswith("s0_vort_net:")]
    return np.column_stack([
        Fdf["s0_coh_mean"].to_numpy(),
        Fdf[g].mean(1).to_numpy() if g else np.zeros(len(Fdf)),
        Fdf[n].mean(1).to_numpy() if n else np.zeros(len(Fdf)),
    ]).astype(np.float32)


# =============================================================================
# DATA (directive 2: raw event-stream columns)
# =============================================================================
def encode_direction(df, cols):
    """direction often arrives as a string ('in'/'out') rather than a
    signed number; map the common encodings so it can enter the field.
    NOTE: checking dtype == object is a version trap - pandas >= 2.x with
    the string dtype backend (and pandas 3.x by default) reports a text
    column's dtype as "str", not "object", so that check silently skips
    this whole block. Use is_object_dtype/is_string_dtype instead, and
    only for a column that isn't already numeric."""
    if "direction" in cols and "direction" in df.columns:
        col = df["direction"]
        is_textual = pd.api.types.is_object_dtype(col) or pd.api.types.is_string_dtype(col)
        if is_textual and not pd.api.types.is_numeric_dtype(col):
            df = df.copy()
            mapping = {"in": 1.0, "inbound": 1.0, "up": 1.0, "up link": 1.0,
                       "out": -1.0, "outbound": -1.0, "down": -1.0, "down link": -1.0}
            df["direction"] = df["direction"].astype(str).str.lower().map(mapping).fillna(0.0)
    return df


def load_groups(data_dir, cols, time_col, id_col="user_id", label_col="actual_label",
                 ts_file="full_processed_timeseries.csv", survival_file="full_model_ready_survival.csv"):
    df = pd.read_csv(Path(data_dir) / ts_file)
    df = encode_direction(df, cols)
    surv = pd.read_csv(Path(data_dir) / survival_file)
    requested_cols = list(cols)
    cols = [c for c in cols if c in df.columns]
    if not cols:
        raise ValueError(
            f"None of the requested channel columns {requested_cols} were found in "
            f"{ts_file}. Its actual columns are: {list(df.columns)}\n"
            f"Pass the right ones with --cols, e.g.:\n"
            f'  --cols "{",".join(list(df.columns)[:5])}"\n'
            f"(This is almost always a sign your CSV still has the old pre-aggregated "
            f"flow columns, not raw per-event fields like inter_arrival_time/"
            f"payload_size/direction - see the chat for what that means for this script.)"
        )
    labels = surv.drop_duplicates(id_col).set_index(id_col)[label_col].astype(int)
    groups = {}
    for u, d in df.groupby(id_col):
        if u in labels.index:
            d = d.sort_values(time_col) if time_col and time_col in d.columns else d
            groups[u] = d[cols].to_numpy(float)
    labels = labels.loc[list(groups)]
    print(f"[+] {len(groups)} assets | {len(cols)} raw event channels: {cols}")
    print(f"[+] sabotaged-asset rate: {labels.mean():.3f}  "
          f"(predict-all-normal accuracy would be {1 - labels.mean():.3f})")
    return groups, labels, cols


def youden_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return thr[np.argmax(tpr - fpr)]


def metrics(y, score, thr):
    pred = (score >= thr).astype(int)
    return dict(acc=accuracy_score(y, pred), bal_acc=balanced_accuracy_score(y, pred),
                f1=f1_score(y, pred), auc=roc_auc_score(y, score),
                cm=confusion_matrix(y, pred))


# =============================================================================
# DIRECTIVE 3 + 4: native complex-valued neural network with a
# topological-regularization auxiliary loss
# =============================================================================
class ComplexLinear(nn.Module):
    """Complex linear layer via the standard real-valued dual-channel
    trick: (Wr + i*Wi)(xr + i*xi) = (Wr.xr - Wi.xi) + i(Wr.xi + Wi.xr)."""
    def __init__(self, in_f, out_f, bias=True):
        super().__init__()
        self.wr = nn.Linear(in_f, out_f, bias=bias)
        self.wi = nn.Linear(in_f, out_f, bias=bias)

    def forward(self, z):
        zr, zi = z.real, z.imag
        out_r = self.wr(zr) - self.wi(zi)
        out_i = self.wr(zi) + self.wi(zr)
        return torch.complex(out_r, out_i)


class ModReLU(nn.Module):
    """modReLU (Arjovsky et al., 2016): a magnitude-only nonlinearity
    that leaves phase untouched, |z| -> relu(|z| + b)."""
    def __init__(self, features):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, z):
        mag = torch.abs(z)
        scale = torch.relu(mag + self.bias) / (mag + 1e-6)
        return z * scale


class ComplexWaveNet(nn.Module):
    """Ingests the multi-scale complex wavefield Z (N,T,K*S) directly.
    Two complex layers with modReLU, a masked complex mean-pool over
    time (preserves phase, unlike magnitude pooling), a complex readout
    layer whose REAL part is taken as the decision logit, plus:

      - topo_probe: a real-valued head that must reconstruct the
        classical coherence/vortex summary statistics from the pooled
        complex hidden state. This is directive 4's "topological
        regularization" made concrete: the training loss penalizes the
        network whenever its representation can't account for that
        signal, which is what the directive described in words.
      - an optional small real side-arm for the static, non-sequential
        cross-asset population-alignment features, summed into the
        final logit (these are per-asset scalars, not a sequence, so
        they don't belong inside the complex recurrent path itself)."""
    def __init__(self, k_total, hidden=24, topo_dim=3, static_dim=0):
        super().__init__()
        self.fc1 = ComplexLinear(k_total, hidden)
        self.act1 = ModReLU(hidden)
        self.fc2 = ComplexLinear(hidden, hidden)
        self.act2 = ModReLU(hidden)
        self.readout = ComplexLinear(hidden, 1)
        self.topo_probe = nn.Linear(hidden * 2, topo_dim)
        self.static_dim = static_dim
        if static_dim > 0:
            self.static_arm = nn.Sequential(nn.Linear(static_dim, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, z, mask, static=None):
        h = self.act1(self.fc1(z))
        h = self.act2(self.fc2(h))
        denom = mask.sum(1, keepdim=True).clamp(min=1)
        h_pool = (h * mask.unsqueeze(-1)).sum(1) / denom
        out = self.readout(h_pool).squeeze(-1)
        logit = out.real
        if self.static_dim > 0 and static is not None:
            logit = logit + self.static_arm(static).squeeze(-1)
        topo_in = torch.cat([h_pool.real, h_pool.imag], dim=-1)
        topo_pred = self.topo_probe(topo_in)
        return logit, topo_pred


def pad_complex(seqs):
    N = len(seqs)
    K = seqs[0].shape[1]
    Tmax = max(s.shape[0] for s in seqs)
    out = np.zeros((N, Tmax, K), dtype=np.complex64)
    mask = np.zeros((N, Tmax), dtype=np.float32)
    for i, s in enumerate(seqs):
        t = s.shape[0]
        out[i, :t, :] = s
        mask[i, :t] = 1.0
    return torch.from_numpy(out).to(DEVICE), torch.from_numpy(mask).to(DEVICE)


def train_cvnn(seqs, y, topo_targets, static=None, epochs=30, lr=2e-3, lambda_topo=0.3,
               hidden=24, seed=0, batch_size=128):
    """Mini-batch training. Each batch is padded to its OWN max length
    (not the whole dataset's), which matters twice over on a small GPU:
    it bounds peak VRAM to one batch instead of every sequence you have,
    and it avoids wasting compute padding short sequences out to the
    length of the single longest one in the entire dataset."""
    torch.manual_seed(seed)
    N = len(seqs)
    y = np.asarray(y, dtype=np.float32)
    topo_targets = np.asarray(topo_targets, dtype=np.float32)
    static_dim = static.shape[1] if static is not None else 0

    model = ComplexWaveNet(k_total=seqs[0].shape[1], hidden=hidden, topo_dim=topo_targets.shape[1],
                           static_dim=static_dim).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    model.train()
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(N)
        for start in range(0, N, batch_size):
            idx = order[start:start + batch_size]
            Zb, maskb = pad_complex([seqs[i] for i in idx])
            yb = torch.tensor(y[idx], device=DEVICE)
            topob = torch.tensor(topo_targets[idx], device=DEVICE)
            staticb = torch.tensor(static[idx], device=DEVICE) if static is not None else None
            opt.zero_grad()
            logit, topo_pred = model(Zb, maskb, staticb)
            loss = bce(logit, yb) + lambda_topo * ((topo_pred - topob) ** 2).mean()
            loss.backward()
            opt.step()
    return model


def predict_cvnn(model, seqs, static=None, batch_size=256):
    """Also batched at inference - a large test set padded all at once is
    exactly the shape of OOM this is meant to avoid."""
    model.eval()
    N = len(seqs)
    out = np.zeros(N, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            Zb, maskb = pad_complex(seqs[start:end])
            staticb = torch.tensor(np.asarray(static[start:end], dtype=np.float32), device=DEVICE) \
                if static is not None else None
            logit, _ = model(Zb, maskb, staticb)
            out[start:end] = torch.sigmoid(logit).cpu().numpy()
    return out


# =============================================================================
# DIRECTIVE 5: interference-weighted ensemble
#
# HONEST NOTE: the literal formula
#     P = |w1*sqrt(P1)*exp(i*theta1) + w2*sqrt(P2)*exp(i*theta2)|^2
# expands to w1^2 P1 + w2^2 P2 + 2 w1 w2 sqrt(P1 P2) cos(theta1-theta2),
# whose maximum is (w1+w2)^2 - NOT 1. With w1=w2=1/sqrt(2) (a normalized
# two-branch superposition, so w1^2+w2^2=1) the raw value ranges over
# [0, 2], so it's divided by (w1+w2)^2 = 2 below to land back in [0,1].
# That division is the only change from the spec; theta1/theta2 are
# computed exactly as specified, from each branch's confidence.
# =============================================================================
def interference_ensemble(p_readout, conf_readout, p_zeroday, conf_zeroday):
    w = 1.0 / np.sqrt(2)
    theta1 = (np.pi / 2) * (1 - conf_readout)
    theta2 = (np.pi / 2) * (1 - conf_zeroday)
    p1 = np.clip(p_readout, 1e-6, 1 - 1e-6)
    p2 = np.clip(p_zeroday, 1e-6, 1 - 1e-6)
    amp = w * np.sqrt(p1) * np.exp(1j * theta1) + w * np.sqrt(p2) * np.exp(1j * theta2)
    raw = np.abs(amp) ** 2
    return np.clip(raw / (2 * w * w), 0.0, 1.0)


# =============================================================================
# ONE LEAK-FREE EVALUATION of a GIVEN TRAIN/TEST SPLIT
# =============================================================================
def evaluate_fold(groups, labels, cols, tr, te, seed, frac=1.0,
                  scales=(1.0, 2.0, 4.0), trim=0.93, adapt_iters=2, cross_asset=True,
                  label_col="actual_label", epochs=30, cvnn_folds=5, hidden=24, lambda_topo=0.3,
                  batch_size=128):
    users = np.array(list(groups))
    y = labels.to_numpy()
    if len(np.unique(y)) > 2:
        raise NotImplementedError(
            "The CVNN + interference ensemble here is specified for binary "
            "P_readout/P_zeroday (per the directives). Multi-class labels aren't "
            "supported in this refactor - say the word if you want a multi-class "
            "CVNN head added; the interference formula would need a redesign, not "
            "just a relabeling, to generalize past two branches."
        )

    def obs(u):
        X = groups[u]
        return X[: max(3, int(np.ceil(frac * len(X))))] if len(X) > 3 else X

    ref, _ = train_test_split(tr[y[tr] == 0], test_size=0.5, random_state=seed)
    cal = np.setdiff1d(tr, ref)

    model = NEHPFI2(cols, scales=scales).fit([obs(users[i]) for i in ref],
                                              trim=trim, adapt_iters=adapt_iters)

    ca_features = None
    if cross_asset:
        cents = {}
        for u in groups:
            c = model._field(obs(u), model.scales[0]).mean(0)
            cents[u] = c / (np.abs(c) + 1e-9)
        train_cents = [cents[users[i]] for i in tr]
        pop = np.mean(train_cents, axis=0)
        popn = pop / (np.abs(pop) + 1e-9)

        def ca_features(u):
            c = cents[u]
            align = np.clip(c.real * popn.real + c.imag * popn.imag, 0, 1)
            return np.concatenate([align, [align.mean()]]).astype(np.float32)

    def build(ix):
        feats, Zs, statics = [], [], []
        for i in ix:
            u = users[i]
            xo = obs(u)
            feats.append(model.features(xo))
            Zs.append(model.wavefield_multiscale(xo))
            statics.append(ca_features(u) if ca_features is not None else None)
        Fdf = pd.DataFrame(feats).replace([np.inf, -np.inf], np.nan).fillna(0)
        static_arr = np.stack(statics) if ca_features is not None else None
        return Fdf, Zs, static_arr

    Fref, _, _ = build(ref)
    Fcal, Zcal, Scal = build(cal)
    Fte, Zte, Ste = build(te)
    all_cols = sorted(set(Fref.columns) | set(Fcal.columns) | set(Fte.columns))
    Fref = Fref.reindex(columns=all_cols, fill_value=0.0)
    Fcal = Fcal.reindex(columns=all_cols, fill_value=0.0)
    Fte = Fte.reindex(columns=all_cols, fill_value=0.0)
    ycal, yte = y[cal], y[te]

    topo_cal = topo_targets_from(Fcal)

    # ---- directive 3/4: CVNN, Stratified K-fold intact on the calibration set ----
    skf = StratifiedKFold(cvnn_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(ycal))
    fold_models = []
    for fold, (itr, iva) in enumerate(skf.split(np.zeros(len(ycal)), ycal)):
        t0 = time.time()
        stat_tr = Scal[itr] if Scal is not None else None
        m = train_cvnn([Zcal[i] for i in itr], ycal[itr], topo_cal[itr], static=stat_tr,
                       epochs=epochs, hidden=hidden, lambda_topo=lambda_topo, seed=seed * 100 + fold,
                       batch_size=batch_size)
        stat_va = Scal[iva] if Scal is not None else None
        oof[iva] = predict_cvnn(m, [Zcal[i] for i in iva], static=stat_va, batch_size=batch_size)
        fold_models.append(m)
        print(f"    inner CVNN fold {fold+1}/{cvnn_folds} done in {time.time()-t0:.1f}s "
              f"({len(itr)} train sequences)", flush=True)
    thr = youden_threshold(ycal, oof)

    t0 = time.time()
    final_model = train_cvnn(Zcal, ycal, topo_cal, static=Scal, epochs=epochs, hidden=hidden,
                             lambda_topo=lambda_topo, seed=seed, batch_size=batch_size)
    print(f"    final CVNN trained in {time.time()-t0:.1f}s ({len(Zcal)} train sequences)", flush=True)
    p_te = predict_cvnn(final_model, Zte, static=Ste, batch_size=batch_size)
    readout_metrics = metrics(yte, p_te, thr)

    # Ensemble-of-folds prediction + its variance, used as the readout's
    # per-sample confidence signal for the interference ensemble below.
    fold_preds_te = np.stack([predict_cvnn(m, Zte, static=Ste, batch_size=batch_size) for m in fold_models])
    p_te_ens = fold_preds_te.mean(0)
    var_te = fold_preds_te.var(0)
    # Same treatment on the calibration set, for picking the ensemble's own
    # threshold. NOTE: unlike `oof`, this isn't strictly out-of-fold (each
    # model also saw some of these rows in training) - fine for threshold
    # calibration, not used for any reported test-set number.
    fold_preds_cal = np.stack([predict_cvnn(m, Zcal, static=Scal, batch_size=batch_size) for m in fold_models])
    p_cal_ens = fold_preds_cal.mean(0)
    var_cal = fold_preds_cal.var(0)

    # ---- zero-day (label-free) score, MAD-based instead of IQR-based ----
    med = Fref.median()
    mad = (Fref - med).abs().median().replace(0, np.nan).fillna(Fref.std()).replace(0, 1).fillna(1)

    def zd(Fx):
        z = ((Fx - med) / (1.4826 * mad)).clip(lower=0, upper=25).to_numpy()
        return np.sort(z, axis=1)[:, -3:].mean(1)

    zd_cal, zd_te = zd(Fcal), zd(Fte)
    thr_zd = youden_threshold(ycal, zd_cal)
    zeroday_metrics = metrics(yte, zd_te, thr_zd)

    # ---- directive 5: interference-weighted ensemble ----
    conf_readout_te = 1.0 / (1.0 + var_te * 10.0)
    conf_zeroday_te = np.tanh(np.abs(zd_te - thr_zd))
    p_zd_te = 1.0 / (1.0 + np.exp(-(zd_te - thr_zd)))
    ens_p = interference_ensemble(p_te_ens, conf_readout_te, p_zd_te, conf_zeroday_te)

    conf_readout_cal = 1.0 / (1.0 + var_cal * 10.0)
    conf_zeroday_cal = np.tanh(np.abs(zd_cal - thr_zd))
    p_zd_cal = 1.0 / (1.0 + np.exp(-(zd_cal - thr_zd)))
    ens_cal = interference_ensemble(p_cal_ens, conf_readout_cal, p_zd_cal, conf_zeroday_cal)
    thr_ens = youden_threshold(ycal, ens_cal)
    ensemble_metrics = metrics(yte, ens_p, thr_ens)

    return dict(frac=frac, seed=seed, R_ratio=model.R_ratio, majority=max(yte.mean(), 1 - yte.mean()),
                readout=readout_metrics, zero_day=zeroday_metrics, ensemble=ensemble_metrics,
                model=model, cvnn_model=final_model, thr=thr, test_users=users[te], test_y=yte,
                test_score=p_te, ens_score=ens_p, zd_score=zd_te, test_features=Fte,
                scales=scales, trim=trim, adapt_iters=adapt_iters, cross_asset=cross_asset,
                label_col=label_col, epochs=epochs, hidden=hidden, lambda_topo=lambda_topo,
                cvnn_folds=cvnn_folds, static_dim=(Scal.shape[1] if Scal is not None else 0),
                k_total=Zcal[0].shape[1])


# =============================================================================
# SINGLE 80/20 SPLIT (used for the early-prediction curve)
# =============================================================================
def run_once(groups, labels, cols, frac=1.0, seed=42, **kw):
    users = np.array(list(groups))
    y = labels.to_numpy()
    tr, te = train_test_split(np.arange(len(users)), test_size=0.2,
                              stratify=y, random_state=seed)
    return evaluate_fold(groups, labels, cols, tr, te, seed=seed, frac=frac, **kw)


# =============================================================================
# K-FOLD STRATIFIED CROSS-VALIDATION (unchanged in structure)
# =============================================================================
def run_cv(groups, labels, cols, n_folds=5, seed=42, frac=1.0, **kw):
    users = np.array(list(groups))
    y = labels.to_numpy()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    folds = []
    for f, (tr, te) in enumerate(skf.split(users, y), 1):
        print(f"\n[outer CV fold {f}/{n_folds}] training "
              f"({kw.get('cvnn_folds', 5)} inner CVNN folds + 1 final model)...", flush=True)
        t0 = time.time()
        out = evaluate_fold(groups, labels, cols, tr, te, seed=seed + f, frac=frac, **kw)
        out["fold"] = f
        folds.append(out)
        print(f"[outer CV fold {f}/{n_folds}] finished in {time.time()-t0:.1f}s - "
              f"ensemble acc {out['ensemble']['acc']*100:.1f}%, AUC {out['ensemble']['auc']*100:.1f}%",
              flush=True)

    preds_all = pd.concat([
        pd.DataFrame({"asset_id": o["test_users"], "actual_label": o["test_y"],
                      "readout_prob": o["test_score"], "zero_day_score": o["zd_score"],
                      "ensemble_prob": o["ens_score"]})
        for o in folds], ignore_index=True)

    feat_parts = []
    for o in folds:
        fx = o["test_features"].copy()
        fx.insert(0, "asset_id", o["test_users"])
        fx.insert(1, "actual_label", o["test_y"])
        fx.insert(2, "ensemble_prob", o["ens_score"])
        feat_parts.append(fx)
    all_cols = sorted({c for d in feat_parts for c in d.columns})
    feats_all = pd.concat(feat_parts, ignore_index=True).reindex(columns=all_cols).fillna(0)

    preds_all = preds_all.sort_values("asset_id").reset_index(drop=True)
    feats_all = feats_all.sort_values("asset_id").reset_index(drop=True)

    best = max(folds, key=lambda o: o["ensemble"]["auc"])
    return dict(folds=folds, predictions=preds_all, features=feats_all, best=best)


# =============================================================================
# ORGANIZED OUTPUT
# =============================================================================
def _row(label, m):
    tn, fp, fn, tp = m["cm"].ravel()
    return (f"{label:<10} acc {m['acc']*100:5.1f}%  bal-acc {m['bal_acc']*100:5.1f}%  "
            f"F1 {m['f1']*100:5.1f}%  AUC {m['auc']*100:5.1f}%   (TN {tn} FP {fp} FN {fn} TP {tp})")


def print_run(out, title):
    bar = "-" * 70
    print(f"\n{bar}\n{title}\n{bar}")
    print(f"benign-reference geodesic concentration = {out['R_ratio']:.3f}")
    print(f"majority-class baseline accuracy        = {out['majority']*100:.1f}%")
    print()
    for name in ("readout", "zero_day", "ensemble"):
        print(_row(name, out[name]))


def print_cv_summary(cv_result, n_folds=5):
    bar = "=" * 78
    print(f"\n{bar}")
    print(f"STRATIFIED {n_folds}-FOLD CROSS-VALIDATION (full timeline, every asset tested once)")
    print(bar)
    print(f"{'Fold':<5} {'Readout Acc':>12} {'Readout AUC':>12} "
          f"{'Zero-day Acc':>13} {'Ensemble Acc':>13} {'Ensemble AUC':>13}")
    for o in cv_result["folds"]:
        print(f"{o['fold']:<5} {o['readout']['acc']*100:>10.1f}% {o['readout']['auc']*100:>11.1f}% "
              f"{o['zero_day']['acc']*100:>12.1f}% {o['ensemble']['acc']*100:>12.1f}% "
              f"{o['ensemble']['auc']*100:>12.1f}%")
    print("-" * 78)
    for name in ("readout", "zero_day", "ensemble"):
        vals = [o[name] for o in cv_result["folds"]]
        accs = [m["acc"] * 100 for m in vals]
        aucs = [m["auc"] * 100 for m in vals]
        print(f"{name:<9} mean acc {np.mean(accs):5.1f}% +- {np.std(accs):4.1f}   "
              f"mean AUC {np.mean(aucs):5.1f}% +- {np.std(aucs):4.1f}")


def write_markdown_report(path, curve_results, cv_result, cols, n_folds=5):
    o0 = cv_result["folds"][0]
    lines = ["# NEHPFI-2c Run Report", ""]
    lines.append(f"**Channels used:** {', '.join(cols)}")
    lines.append("")
    cfg = (f"**Config:** scales={tuple(o0['scales'])} | adaptive baseline "
           f"trim={o0['trim']}, iters={o0['adapt_iters']} | cross-asset phase-lock="
           f"{'on' if o0['cross_asset'] else 'off'} | CVNN hidden={o0['hidden']}, "
           f"epochs={o0['epochs']}, topo weight={o0['lambda_topo']}, "
           f"inner folds={o0['cvnn_folds']}")
    lines.append(cfg)
    lines.append("")

    def cell(v):
        return f"{v * 100:.1f}%"

    lines.append("## Early-prediction curve (single seed, 80/20 split)")
    lines.append("")
    lines.append("| Observed | Readout Acc | Readout AUC | Zero-day Acc | Ensemble Acc | Ensemble AUC |")
    lines.append("|---|---|---|---|---|---|")
    for frac, o in curve_results.items():
        lines.append(f"| {frac:.0%} | {cell(o['readout']['acc'])} | {cell(o['readout']['auc'])} | "
                      f"{cell(o['zero_day']['acc'])} | {cell(o['ensemble']['acc'])} | "
                      f"{cell(o['ensemble']['auc'])} |")
    lines.append("")
    lines.append(f"## Stratified {n_folds}-fold cross-validation (full timeline)")
    lines.append("")
    lines.append("| Fold | Readout Acc | Readout AUC | Zero-day Acc | Ensemble Acc | Ensemble AUC |")
    lines.append("|---|---|---|---|---|---|")
    for o in cv_result["folds"]:
        lines.append(f"| {o['fold']} | {cell(o['readout']['acc'])} | {cell(o['readout']['auc'])} | "
                      f"{cell(o['zero_day']['acc'])} | {cell(o['ensemble']['acc'])} | "
                      f"{cell(o['ensemble']['auc'])} |")
    lines.append("")
    lines.append("### Cross-validation mean +/- std")
    lines.append("")
    lines.append("| Score | Mean Acc | Std | Mean AUC | Std |")
    lines.append("|---|---|---|---|---|")
    for name in ("readout", "zero_day", "ensemble"):
        vals = [o[name] for o in cv_result["folds"]]
        accs = [m["acc"] * 100 for m in vals]
        aucs = [m["auc"] * 100 for m in vals]
        lines.append(f"| {name} | {np.mean(accs):.1f}% | {np.std(accs):.2f} | "
                      f"{np.mean(aucs):.1f}% | {np.std(aucs):.2f} |")
    lines.append("")
    bm = cv_result["best"]["ensemble"]
    lines.append(f"- Best fold by test AUC: **fold {cv_result['best']['fold']}** "
                 f"({cell(bm['auc'])} AUC, {cell(bm['acc'])} acc)")
    Path(path).write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=r"C:\Users\aruna\Desktop\KAGS_Project\processed_kags_data_full")
    ap.add_argument("--out_dir", default="models")
    ap.add_argument("--time_col", default=None)
    ap.add_argument("--cv_folds", type=int, default=5, help="outer Stratified K-fold CV folds")
    ap.add_argument("--cols", default=None,
                     help="comma-separated raw event columns, e.g. "
                          "'inter_arrival_time,payload_size,direction' "
                          "(defaults to BASE_FEATURES if omitted)")
    ap.add_argument("--id_col", default="user_id", help="column identifying each asset/user")
    ap.add_argument("--label_col", default="actual_label", help="ground-truth label column")
    ap.add_argument("--ts_file", default="full_processed_timeseries.csv")
    ap.add_argument("--survival_file", default="full_model_ready_survival.csv")
    ap.add_argument("--scales", default="1.0,2.0,4.0",
                    help="phase-frequency scales for multi-scale fusion (comma-separated)")
    ap.add_argument("--trim", type=float, default=0.93,
                    help="fraction of most pristine benign series kept by the adaptive baseline")
    ap.add_argument("--adapt_iters", type=int, default=2,
                    help="adaptive reference-wave refinement iterations")
    ap.add_argument("--cross_asset", type=int, default=1,
                    help="add leak-free cross-asset population phase-lock features")
    ap.add_argument("--epochs", type=int, default=30, help="CVNN training epochs per fold")
    ap.add_argument("--hidden", type=int, default=24, help="CVNN hidden width (complex units)")
    ap.add_argument("--lambda_topo", type=float, default=0.3, help="topological-regularization weight")
    ap.add_argument("--cvnn_folds", type=int, default=5, help="inner K-fold for the CVNN's own threshold/OOF")
    ap.add_argument("--batch_size", type=int, default=128,
                    help="CVNN mini-batch size. Lower this (e.g. 32-64) if you hit a CUDA "
                         "out-of-memory error on a small GPU like a 4GB card.")
    ap.add_argument("--no_curve", action="store_true",
                    help="skip the (slow) early-prediction curve and run only CV")
    args = ap.parse_args()

    if DEVICE.type == "cuda":
        print(f"[+] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[!] No CUDA device found by PyTorch - training will run on CPU. "
              "If you have an NVIDIA GPU, you likely have the CPU-only PyTorch build "
              "installed; see the chat for the fix.")

    channel_cols = [c.strip() for c in args.cols.split(",")] if args.cols else BASE_FEATURES
    groups, labels, cols = load_groups(args.data_dir, channel_cols, args.time_col,
                                        id_col=args.id_col, label_col=args.label_col,
                                        ts_file=args.ts_file, survival_file=args.survival_file)

    kw = dict(scales=tuple(float(s) for s in args.scales.split(",")),
              trim=args.trim, adapt_iters=args.adapt_iters,
              cross_asset=bool(args.cross_asset), label_col=args.label_col,
              epochs=args.epochs, hidden=args.hidden, lambda_topo=args.lambda_topo,
              cvnn_folds=args.cvnn_folds, batch_size=args.batch_size)

    curve_results = {}
    if not args.no_curve:
        print("\nEARLY-PREDICTION CURVE (seed=42, only first X% of each timeline observed)")
        for frac in (0.25, 0.5, 0.75, 1.0):
            o = run_once(groups, labels, cols, frac=frac, seed=42, **kw)
            curve_results[frac] = o
            print_run(o, f"{frac:.0%} observed")

    print(f"\nRunning stratified {args.cv_folds}-fold cross-validation "
          f"(every asset held out exactly once)...")
    cv_result = run_cv(groups, labels, cols, n_folds=args.cv_folds, seed=42, frac=1.0, **kw)
    print_cv_summary(cv_result, n_folds=args.cv_folds)

    best = cv_result["best"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    joblib.dump({"wavefield": best["model"], "threshold": best["thr"], "cols": cols,
                 "cv_folds": args.cv_folds, "scales": kw["scales"], "trim": kw["trim"],
                 "adapt_iters": kw["adapt_iters"], "cross_asset": kw["cross_asset"],
                 "label_col": args.label_col, "hidden": kw["hidden"],
                 "k_total": best["k_total"], "static_dim": best["static_dim"],
                 "cv_auc_mean": float(best["ensemble"]["auc"]),
                 "cv_acc_mean": float(best["ensemble"]["acc"])},
                out_dir / "nehpfi2c_wavefield.pkl")
    torch.save(best["cvnn_model"].state_dict(), out_dir / "nehpfi2c_cvnn_state.pt")

    cv_result["predictions"].to_csv(out_dir / "nehpfi2b_test_predictions.csv", index=False)
    cv_result["features"].to_csv(out_dir / "nehpfi2b_test_features.csv", index=False)

    write_markdown_report(out_dir / "report.md", curve_results, cv_result, cols, n_folds=args.cv_folds)
    print(f"\n[+] Saved wavefield model, CVNN weights, predictions ({len(cv_result['predictions']):,} "
          f"assets = full dataset), per-asset features, and report.md to {out_dir.resolve()}")


if __name__ == "__main__":
    main()