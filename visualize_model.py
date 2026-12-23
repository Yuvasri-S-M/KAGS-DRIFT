"""
KAGS-DRIFT v0.10.0 — Comprehensive Model Visualization Script
==============================================================
Generates 8 key plots from the trained model and benchmark data.

Usage (from the merged2 directory with the venv active):
    python visualize_model.py

Outputs all figures to  plots/  (created automatically).
"""
from __future__ import annotations

import os
import sys

# ── make src importable when run directly from the project root ────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import joblib
import matplotlib
matplotlib.use("Agg")          # no GUI required
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from kags_drift.detectors import label_active
from kags_drift.experiment import build_benchmark, domain_features
from kags_drift.model import load_artifact
from kags_drift.simulate import DOMAINS, RETAIL

# ── configuration ──────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "gbm.joblib")
OUT_DIR    = os.path.join(os.path.dirname(__file__), "plots")
N_CLIENTS  = 600          # enough for reliable curves; increase for more stable results
SEED       = 42
FPR_BUDGET = 0.05
DOMAIN     = RETAIL

ATTACK_COLORS = {
    "takeover_abrupt":   "#e74c3c",
    "takeover_slow":     "#e67e22",
    "takeover_adaptive": "#8e44ad",
}
BENIGN_COLORS = {
    "benign":     "#2ecc71",
    "life_event": "#3498db",
    "travel":     "#1abc9c",
}
ALL_EP_COLORS = {**ATTACK_COLORS, **BENIGN_COLORS}

# ── helpers ────────────────────────────────────────────────────────────────────
def _smooth(s, k=3):
    return s.groupby(s.index // 1).transform(lambda x: x)  # no-op groupby trick
    # actual rolling done inline per client


def _per_client_score(model, feats, cols, smooth_k=3):
    p = pd.Series(model.predict_proba(feats[cols])[:, 1], index=feats.index)
    return feats.groupby("client_id")[["client_id"]].transform(
        lambda _: None
    )  # unused — inline below


def score_feats(model, feats, cols, smooth_k=3):
    raw = pd.Series(model.predict_proba(feats[cols])[:, 1], index=feats.index)
    return raw.groupby(feats["client_id"]).transform(
        lambda s: s.rolling(smooth_k, min_periods=1).mean()
    )


os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 — Load artifact & build benchmark
# ─────────────────────────────────────────────────────────────────────────────
print("Loading trained model …")
art = load_artifact(MODEL_PATH)
model    = art["model"]
cols     = art["cols"]
dims     = art["dims"]
thr      = art["threshold"]
smooth_k = art.get("smooth_k", 3)
domain   = DOMAINS.get(art.get("domain", "retail"), RETAIL)

print(f"  Model threshold: {thr:.4f}  |  features: {len(cols)}  |  domain: {domain.name}")

print(f"Building {N_CLIENTS}-client benchmark (seed={SEED}) …")
sessions, clients, theta, cap = build_benchmark(N_CLIENTS, FPR_BUDGET, SEED, domain)
feats = domain_features(sessions, clients, domain)

print(f"  Feature matrix: {feats.shape[0]} rows × {feats.shape[1]} cols")

scores = score_feats(model, feats, cols, smooth_k)
labels = label_active(feats, clients)

# Map client episode to each row
ep_map = clients.set_index("client_id")["episode"]
feats_ep = feats["client_id"].map(ep_map)

# Per-client max score
mx = scores.groupby(feats["client_id"]).max()
cm_ = clients.set_index("client_id")
val_ids     = cm_.index[(cm_.split == "val")   & (~cm_.is_attack)]
test_ids    = cm_.index[(cm_.split == "test")]
attack_ids  = cm_.index[cm_.is_attack]
benign_ids  = cm_.index[~cm_.is_attack]


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1 — Feature Importance (GBM)
# ─────────────────────────────────────────────────────────────────────────────
print("Plot 1 — Feature importance …")

# Works for HistGradientBoosting; falls back to EnsembleWrapper's first HGB sub-model
def get_importances(m, cols):
    if hasattr(m, "feature_importances_"):
        return m.feature_importances_
    if hasattr(m, "models"):                # EnsembleWrapper
        hgb = m.models.get("hgb") or list(m.models.values())[0]
        if hasattr(hgb, "feature_importances_"):
            return hgb.feature_importances_
    return None

imp = get_importances(model, cols)

if imp is not None:
    fig, ax = plt.subplots(figsize=(10, max(5, len(cols) * 0.32)))
    idx = np.argsort(imp)
    colors_bar = ["#e74c3c" if imp[i] > np.percentile(imp, 75) else "#3498db" for i in idx]
    ax.barh([cols[i] for i in idx], imp[idx], color=colors_bar)
    ax.set_xlabel("Gain-based Feature Importance")
    ax.set_title("Feature Importance — Trained GBM Model\n(red = top 25% most important)")
    ax.axvline(np.median(imp), ls="--", color="gray", lw=1, label=f"median = {np.median(imp):.4f}")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "01_feature_importance.png"), dpi=150)
    plt.close(fig)
    print("  Saved 01_feature_importance.png")
else:
    print("  Skipped (model does not expose feature_importances_)")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2 — ROC Curve (per attack type + overall)
# ─────────────────────────────────────────────────────────────────────────────
print("Plot 2 — ROC curves …")
fig, ax = plt.subplots(figsize=(7, 6))
test_mask = feats["client_id"].isin(test_ids)
tf = feats[test_mask].copy()
ts = scores[test_mask]
tl = labels[test_mask]
te_ep = feats_ep[test_mask]

# Overall
fpr_r, tpr_r, _ = roc_curve(tl, ts)
roc_auc_val = auc(fpr_r, tpr_r)
ax.plot(fpr_r, tpr_r, color="#2c3e50", lw=2.5,
        label=f"Overall AUC = {roc_auc_val:.3f}")

for ep, color in ATTACK_COLORS.items():
    mask = te_ep == ep
    if mask.sum() == 0:
        continue
    y_ep = tl[mask]
    s_ep = ts[mask]
    if y_ep.nunique() < 2:
        continue
    fpr_e, tpr_e, _ = roc_curve(y_ep, s_ep)
    ep_auc = auc(fpr_e, tpr_e)
    label_str = ep.replace("takeover_", "").capitalize()
    ax.plot(fpr_e, tpr_e, color=color, lw=1.8, ls="--",
            label=f"{label_str} AUC = {ep_auc:.3f}")

ax.plot([0, 1], [0, 1], "k:", lw=1)
ax.axvline(FPR_BUDGET, ls="--", color="gray", lw=1, label=f"FPR budget = {FPR_BUDGET:.0%}")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — GBM Drift Detector\n(test split, per attack type)")
ax.legend(fontsize=9)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "02_roc_curve.png"), dpi=150)
plt.close(fig)
print("  Saved 02_roc_curve.png")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3 — Precision-Recall Curve
# ─────────────────────────────────────────────────────────────────────────────
print("Plot 3 — Precision-Recall curve …")
fig, ax = plt.subplots(figsize=(7, 6))
prec_all, rec_all, thrs = precision_recall_curve(tl, ts)
pr_auc_val = auc(rec_all, prec_all)
ax.plot(rec_all, prec_all, color="#2c3e50", lw=2.5,
        label=f"Overall PR-AUC = {pr_auc_val:.3f}")

for ep, color in ATTACK_COLORS.items():
    mask = te_ep == ep
    if mask.sum() == 0:
        continue
    y_ep = tl[mask]
    s_ep = ts[mask]
    if y_ep.nunique() < 2:
        continue
    prec_e, rec_e, _ = precision_recall_curve(y_ep, s_ep)
    ep_auc = auc(rec_e, prec_e)
    label_str = ep.replace("takeover_", "").capitalize()
    ax.plot(rec_e, prec_e, color=color, lw=1.8, ls="--",
            label=f"{label_str} PR-AUC = {ep_auc:.3f}")

baseline_pos = float(tl.mean())
ax.axhline(baseline_pos, ls=":", color="gray", lw=1, label=f"Random = {baseline_pos:.2f}")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve — GBM Drift Detector\n(test split)")
ax.legend(fontsize=9)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "03_precision_recall.png"), dpi=150)
plt.close(fig)
print("  Saved 03_precision_recall.png")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 4 — Score Distribution (attack vs. benign)
# ─────────────────────────────────────────────────────────────────────────────
print("Plot 4 — Score distributions …")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: per-session scores
ax = axes[0]
for ep, color in ALL_EP_COLORS.items():
    mask = te_ep == ep
    s_ep = ts[mask]
    if len(s_ep) == 0:
        continue
    label = ep.replace("_", " ").title()
    ls = "-" if ep.startswith("takeover") else "--"
    ax.hist(s_ep, bins=60, alpha=0.45, color=color, label=label,
            density=True, histtype="step", lw=2, linestyle=ls)
ax.axvline(thr, color="red", lw=2, ls="-", label=f"Threshold = {thr:.3f}")
ax.set_xlabel("Per-Session Alert Score")
ax.set_ylabel("Density")
ax.set_title("Score Distribution by Episode\n(per session, test split)")
ax.legend(fontsize=8, ncol=2)

# Right: per-entity max scores
ax = axes[1]
te_cm = cm_[cm_.split == "test"]
for ep, color in ALL_EP_COLORS.items():
    ep_ids = te_cm.index[te_cm.episode == ep]
    if len(ep_ids) == 0:
        continue
    mx_ep = mx.reindex(ep_ids).dropna()
    label = ep.replace("_", " ").title()
    ls = "-" if ep.startswith("takeover") else "--"
    ax.hist(mx_ep, bins=40, alpha=0.45, color=color, label=label,
            density=True, histtype="step", lw=2, linestyle=ls)
ax.axvline(thr, color="red", lw=2, ls="-", label=f"Threshold = {thr:.3f}")
ax.set_xlabel("Per-Entity Max Score")
ax.set_ylabel("Density")
ax.set_title("Max-Score Distribution by Episode\n(per entity, test split)")
ax.legend(fontsize=8, ncol=2)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "04_score_distributions.png"), dpi=150)
plt.close(fig)
print("  Saved 04_score_distributions.png")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 5 — Detection Rate & False Alarm Rate by Episode
# ─────────────────────────────────────────────────────────────────────────────
print("Plot 5 — Detection rates …")
te_cm = cm_[cm_.split == "test"]
det_rows = []
for ep in ["takeover_abrupt", "takeover_slow", "takeover_adaptive"]:
    ep_ids = te_cm.index[te_cm.episode == ep]
    if len(ep_ids) == 0:
        continue
    caught = 0
    total  = 0
    for cid in ep_ids:
        row = clients[clients.client_id == cid].iloc[0]
        w = feats[(feats.client_id == cid) &
                  (feats.t >= row.onset) & (feats.t <= row.cashout)]
        if len(w) == 0:
            continue
        total += 1
        if scores[w.index].max() > thr:
            caught += 1
    det_rows.append({"Episode": ep.replace("takeover_", "").title(),
                     "Detected (%)": 100 * caught / max(total, 1),
                     "Missed (%)":   100 * (1 - caught / max(total, 1))})

fa_rows = []
for ep in ["benign", "life_event", "travel"]:
    ep_ids = te_cm.index[te_cm.episode == ep]
    if len(ep_ids) == 0:
        continue
    fa = (mx.reindex(ep_ids).fillna(0) > thr).mean()
    fa_rows.append({"Episode": ep.replace("_", " ").title(),
                    "False Alarm Rate (%)": 100 * fa})

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: detection rates
ax = axes[0]
if det_rows:
    df_det = pd.DataFrame(det_rows)
    x = np.arange(len(df_det))
    bar_colors = [ATTACK_COLORS.get(f"takeover_{r['Episode'].lower()}", "#999")
                  for r in det_rows]
    bars = ax.bar(df_det["Episode"], df_det["Detected (%)"],
                  color=[ATTACK_COLORS["takeover_abrupt"],
                         ATTACK_COLORS["takeover_slow"],
                         ATTACK_COLORS["takeover_adaptive"]][:len(det_rows)],
                  edgecolor="white", linewidth=1.5)
    for bar, row in zip(bars, det_rows):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 1.5,
                f"{row['Detected (%)']:.1f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Detection Rate (%)")
    ax.set_title(f"Detected Before Cash-Out\n(test split, threshold = {thr:.4f})")
    ax.axhline(100, ls="--", color="gray", lw=1)

# Right: false alarm rates
ax = axes[1]
if fa_rows:
    df_fa = pd.DataFrame(fa_rows)
    fa_colors = [BENIGN_COLORS.get(r["Episode"].lower().replace(" ", "_"), "#aaa")
                 for r in fa_rows]
    bars = ax.bar(df_fa["Episode"], df_fa["False Alarm Rate (%)"],
                  color=[BENIGN_COLORS.get(ep, "#aaa")
                         for ep in ["benign", "life_event", "travel"]][:len(fa_rows)],
                  edgecolor="white", linewidth=1.5)
    for bar, row in zip(bars, fa_rows):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                f"{row['False Alarm Rate (%)']:.1f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.axhline(FPR_BUDGET * 100, ls="--", color="red", lw=1.5,
               label=f"Budget = {FPR_BUDGET:.0%}")
    ax.set_ylim(0, max(15, df_fa["False Alarm Rate (%)"].max() + 5))
    ax.set_ylabel("False Alarm Rate (%)")
    ax.set_title("False Alarm Rate on Non-Attack Episodes\n(test split)")
    ax.legend(fontsize=9)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "05_detection_and_false_alarm.png"), dpi=150)
plt.close(fig)
print("  Saved 05_detection_and_false_alarm.png")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 6 — Kinematic Trajectories (d, V, A, E) for example clients
# ─────────────────────────────────────────────────────────────────────────────
print("Plot 6 — Kinematic trajectories …")
episodes_to_show = ["life_event", "travel", "takeover_slow", "takeover_adaptive"]
te_cm = cm_[cm_.split == "test"]

fig, axes = plt.subplots(4, len(episodes_to_show), figsize=(16, 12), sharex=False)
KINEMATIC_LABELS = ["Behavioral Distance (d)", "Drift Velocity (V)",
                    "Drift Acceleration (A)", "Drift Energy (E)"]
KINEMATIC_COLS   = ["d", "V", "A", "E"]
KINEMATIC_COLORS = ["#2c3e50", "#27ae60", "#e67e22", "#8e44ad"]

for col_idx, ep in enumerate(episodes_to_show):
    ep_ids = te_cm.index[te_cm.episode == ep]
    if len(ep_ids) == 0:
        for row_idx in range(4):
            axes[row_idx, col_idx].axis("off")
        continue
    cid = ep_ids[0]
    g = feats[feats.client_id == cid].sort_values("t")
    gs = scores[g.index]
    client_row = clients[clients.client_id == cid].iloc[0]

    for row_idx, (kin_col, kin_label, kin_color) in enumerate(
            zip(KINEMATIC_COLS, KINEMATIC_LABELS, KINEMATIC_COLORS)):
        ax = axes[row_idx, col_idx]
        if kin_col not in g.columns:
            ax.axis("off")
            continue
        ax.plot(g.t, g[kin_col], color=kin_color, lw=1.8, alpha=0.9)
        if kin_col == "d":
            ax.scatter(g.t, g["d"], s=6, color=kin_color, alpha=0.4, zorder=3)
        # onset / cashout lines
        if client_row.is_attack and not pd.isna(client_row.onset):
            ax.axvline(client_row.onset,   color="red",  ls="--", lw=1.5,
                       label="onset" if row_idx == 0 else "")
            ax.axvline(client_row.cashout, color="black", ls="--", lw=1.5,
                       label="cash-out" if row_idx == 0 else "")
        if row_idx == 0:
            ax.set_title(
                ep.replace("_", " ").title() + ("\n(ATTACK)" if client_row.is_attack else "\n(Benign)"),
                fontsize=10, color="red" if client_row.is_attack else "green"
            )
            if client_row.is_attack:
                ax.legend(fontsize=7, loc="upper left")
        if col_idx == 0:
            ax.set_ylabel(kin_label, fontsize=9)
        if row_idx == 3:
            ax.set_xlabel("Day", fontsize=9)

fig.suptitle("Kinematic Trajectories — Example Customers (Test Split)", fontsize=13, y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "06_kinematic_trajectories.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("  Saved 06_kinematic_trajectories.png")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 7 — Score Time-Series for Example Clients (with alert threshold line)
# ─────────────────────────────────────────────────────────────────────────────
print("Plot 7 — Score time-series …")
episodes_to_show_ts = ["life_event", "travel", "takeover_abrupt",
                        "takeover_slow", "takeover_adaptive", "benign"]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for ax_idx, ep in enumerate(episodes_to_show_ts):
    ax = axes[ax_idx]
    ep_ids = te_cm.index[te_cm.episode == ep]
    if len(ep_ids) == 0:
        ax.axis("off")
        continue
    cid = ep_ids[0]
    g   = feats[feats.client_id == cid].sort_values("t")
    gs  = scores[g.index]
    client_row = clients[clients.client_id == cid].iloc[0]
    color = ALL_EP_COLORS.get(ep, "#555")

    ax.plot(g.t, gs.values, color=color, lw=2, label="Alert score")
    ax.fill_between(g.t, 0, gs.values, alpha=0.15, color=color)
    ax.axhline(thr, color="red", lw=2, ls="--", label=f"Threshold ({thr:.3f})")
    ax.axhline(0.7 * thr, color="orange", lw=1, ls=":", label="Watch (70%)")

    if client_row.is_attack and not pd.isna(client_row.onset):
        ax.axvspan(client_row.onset, client_row.cashout,
                   alpha=0.12, color="red", label="Attack window")
        ax.axvline(client_row.onset,   color="red",  ls="--", lw=1.2)
        ax.axvline(client_row.cashout, color="black", ls="--", lw=1.2)

    alerted = gs.values > thr
    if alerted.any():
        first_alert_t = g.t.values[alerted][0]
        ax.axvline(first_alert_t, color="purple", ls="-.", lw=1.5, label="First alert")

    ep_title = ep.replace("_", " ").title()
    is_atk = client_row.is_attack
    ax.set_title(f"{ep_title}\n({'ATTACK' if is_atk else 'Benign'})",
                 color="red" if is_atk else "green", fontsize=10)
    ax.set_xlabel("Day")
    ax.set_ylabel("Alert Score")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=7, loc="upper left")

fig.suptitle("Score Time-Series — Example Customers (Test Split)\nRed dashed = alert threshold",
             fontsize=12)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "07_score_timeseries.png"), dpi=150)
plt.close(fig)
print("  Saved 07_score_timeseries.png")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 8 — Confusion Matrix (at calibrated threshold)
# ─────────────────────────────────────────────────────────────────────────────
print("Plot 8 — Confusion matrix …")
te_client_ids = te_cm.index
mx_te   = mx.reindex(te_client_ids).fillna(0)
y_true  = cm_.loc[te_client_ids, "is_attack"].astype(int)
y_pred  = (mx_te > thr).astype(int)

cm_matrix = confusion_matrix(y_true, y_pred)
tn, fp_c, fn, tp = cm_matrix.ravel()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: confusion matrix heatmap
ax = axes[0]
cm_norm = cm_matrix.astype(float) / cm_matrix.sum(axis=1, keepdims=True)
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
for i in range(2):
    for j in range(2):
        ax.text(j, i,
                f"{cm_matrix[i, j]}\n({cm_norm[i, j]:.1%})",
                ha="center", va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black",
                fontsize=13, fontweight="bold")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["Predicted\nBenign", "Predicted\nAttack"], fontsize=11)
ax.set_yticklabels(["Actual\nBenign", "Actual\nAttack"], fontsize=11)
ax.set_title(f"Confusion Matrix (per entity, threshold = {thr:.4f})\n"
             f"TP={tp}  FP={fp_c}  FN={fn}  TN={tn}", fontsize=10)

# Right: key metrics bar chart
ax = axes[1]
precision_val = tp / max(tp + fp_c, 1)
recall_val    = tp / max(tp + fn,   1)
f1_val        = 2 * precision_val * recall_val / max(precision_val + recall_val, 1e-9)
specificity   = tn / max(tn + fp_c, 1)
fpr_actual    = fp_c / max(fp_c + tn, 1)

metrics = {
    "Precision": precision_val,
    "Recall\n(Detection Rate)": recall_val,
    "F1 Score": f1_val,
    "Specificity": specificity,
    "False Alarm\nRate": fpr_actual,
    "ROC-AUC": roc_auc_val,
}
metric_colors = ["#27ae60", "#3498db", "#9b59b6", "#1abc9c", "#e74c3c", "#f39c12"]
bars = ax.barh(list(metrics.keys()), list(metrics.values()),
               color=metric_colors, edgecolor="white", linewidth=1)
for bar, val in zip(bars, metrics.values()):
    ax.text(min(val + 0.015, 0.98), bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", ha="left", fontsize=11, fontweight="bold")
ax.set_xlim(0, 1.05)
ax.set_xlabel("Score")
ax.set_title("Key Performance Metrics\n(per entity, test split)")
ax.axvline(0.5, ls="--", color="gray", lw=1)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "08_confusion_matrix_and_metrics.png"), dpi=150)
plt.close(fig)
print("  Saved 08_confusion_matrix_and_metrics.png")


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("All plots saved to:", os.path.abspath(OUT_DIR))
print("=" * 60)
print(f"\nKey metrics (test split, threshold = {thr:.4f}):")
print(f"  ROC-AUC         : {roc_auc_val:.4f}")
print(f"  PR-AUC          : {pr_auc_val:.4f}")
print(f"  Precision       : {precision_val:.4f}")
print(f"  Recall          : {recall_val:.4f}")
print(f"  F1 Score        : {f1_val:.4f}")
print(f"  False Alarm Rate: {fpr_actual:.4f}  (budget = {FPR_BUDGET:.2f})")
print("\nPlots generated:")
for i, name in enumerate([
    "01_feature_importance.png",
    "02_roc_curve.png",
    "03_precision_recall.png",
    "04_score_distributions.png",
    "05_detection_and_false_alarm.png",
    "06_kinematic_trajectories.png",
    "07_score_timeseries.png",
    "08_confusion_matrix_and_metrics.png",
], 1):
    print(f"  {name}")
