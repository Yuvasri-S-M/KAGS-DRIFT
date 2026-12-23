"""Visual diagnostics for a saved alert-model artifact (joblib)."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from .detectors import label_active
from .experiment import build_benchmark, plot_examples
from .features import build_features, cohort_baseline
from .model import load_artifact
from .simulate import DOMAINS


def _require_matplotlib(show: bool):
    try:
        import matplotlib
    except ImportError as e:
        raise SystemExit(
            "matplotlib is required for plots. Install with: pip install -e \".[plots]\"  or  pip install matplotlib"
        ) from e
    if show:
        matplotlib.use("TkAgg")
    else:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def features_for_artifact(sessions, clients, art):
    """Rebuild batch features the same way ``train_model`` does for this artifact."""
    dom = DOMAINS[art["domain"]]
    dims = list(art["dims"])
    signals = list(art.get("signals") or [])
    baseline = art.get("baseline")
    if baseline is None and dom.cohort:
        baseline = cohort_baseline(sessions, clients, dims, signals)
    sd_prior = art.get("sd_prior")
    feats = build_features(
        sessions,
        dims=dims,
        action_idx=dom.action_idx,
        base_days=art.get("base_days", dom.base_days),
        baseline=baseline,
        signal_cols=signals,
        ext=bool(art.get("ext")),
        robust_baseline=bool(art.get("robust_baseline")),
        sd_prior=None if sd_prior is None else np.array(sd_prior, dtype=float),
    )
    ref = art.get("nehpfi_ref")
    if ref is not None:
        from .nehpfi import NH_COLS

        feats = feats.join(ref.transform(feats))
        for c in NH_COLS:
            if c not in art["cols"]:
                pass
    return feats, dom


def batch_smoothed_scores(feats, art) -> pd.Series:
    model = art["model"]
    cols = art["cols"]
    k = int(art["smooth_k"])
    p = pd.Series(model.predict_proba(feats[cols])[:, 1], index=feats.index)
    sm = p.groupby(feats["client_id"]).transform(lambda s: s.rolling(k, min_periods=1).mean())
    if art.get("ensemble") and "nh_zd_p" in feats.columns:
        from .nehpfi import ensemble_score

        sm = pd.Series(ensemble_score(sm.to_numpy(), feats["nh_zd_p"].to_numpy()), index=feats.index)
    return sm


def _feature_importance(art) -> pd.Series:
    cols = list(art["cols"])
    model = art["model"]
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
        if len(imp) == len(cols):
            return pd.Series(imp, index=cols).sort_values(ascending=False)
    if hasattr(model, "models") and hasattr(model, "weights"):
        acc = np.zeros(len(cols))
        wsum = 0.0
        for (_, sub), w in zip(model.models.items(), model.weights):
            if hasattr(sub, "feature_importances_"):
                imp = np.asarray(sub.feature_importances_, dtype=float)
                if len(imp) == len(cols):
                    acc += float(w) * imp
                    wsum += float(w)
            elif hasattr(sub, "named_steps"):
                clf = sub.named_steps.get("clf")
                if clf is not None and hasattr(clf, "coef_"):
                    acc += float(w) * np.abs(clf.coef_.ravel())
                    wsum += float(w)
        if wsum > 0:
            return pd.Series(acc / wsum, index=cols).sort_values(ascending=False)
    from sklearn.inspection import permutation_importance

    return pd.Series(dtype=float)


def _per_client_max(scores: pd.Series, feats: pd.DataFrame) -> pd.Series:
    f = feats[["client_id"]].assign(score=scores.to_numpy())
    return f.groupby("client_id")["score"].max()


def _detection_summary(scores: pd.Series, feats: pd.DataFrame, clients: pd.DataFrame, thr: float) -> pd.DataFrame:
    cm = clients.set_index("client_id")
    f = feats[["client_id", "t"]].assign(score=scores.to_numpy())
    te = cm[cm.split == "test"]
    rows = []
    for ep, g in te[te.is_attack].groupby("episode"):
        det = 0
        for cid, row in g.iterrows():
            w = f[(f.client_id == cid) & (f.t >= row.onset) & (f.t <= row.cashout)]
            if (w.score > thr).any():
                det += 1
        rows.append(dict(episode=ep, n=len(g), detect_before_cashout=det / max(len(g), 1)))
    non = te[~te.is_attack]
    mx = _per_client_max(scores, feats)
    fa = (mx.reindex(non.index).fillna(-np.inf) > thr).mean()
    rows.append(dict(episode="ALL non-attack FA", n=len(non), detect_before_cashout=fa))
    return pd.DataFrame(rows)


def run_plot_model(
    model_path: str,
    out_dir: str,
    *,
    clients: int = 1200,
    seed: int = 7,
    fpr: float = 0.05,
    show: bool = False,
) -> str:
    """Load artifact, replay on a fresh synthetic benchmark, write PNGs + CSV summaries."""
    plt = _require_matplotlib(show)
    art = load_artifact(model_path)
    to = art.get("trained_on") or {}
    if to.get("clients"):
        clients = int(to["clients"])
    if to.get("seed") is not None:
        seed = int(to["seed"])
    if to.get("source") == "synthetic" and to.get("domain"):
        domain = to["domain"]
    else:
        domain = art["domain"]

    os.makedirs(out_dir, exist_ok=True)
    sessions, cl, theta, cap = build_benchmark(clients, fpr, seed, domain)
    feats, dom = features_for_artifact(sessions, cl, art)
    scores = batch_smoothed_scores(feats, art)
    thr = float(art["threshold"])
    cols = list(art["cols"])
    y = label_active(feats, cl)

    # --- feature importance
    imp = _feature_importance(art)
    if imp.empty:
        from sklearn.inspection import permutation_importance

        te_idx = feats["client_id"].isin(cl.loc[cl.split == "test", "client_id"])
        sub = feats.loc[te_idx].sample(n=min(8000, te_idx.sum()), random_state=seed)
        pi = permutation_importance(
            art["model"], sub[cols], label_active(sub, cl), n_repeats=5, random_state=seed, n_jobs=1
        )
        imp = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False)
    imp.to_csv(os.path.join(out_dir, "feature_importance.csv"))
    top = imp.head(min(25, len(imp)))
    fig, ax = plt.subplots(figsize=(10, max(4, 0.28 * len(top))))
    top.iloc[::-1].plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("importance (model-native or permutation)")
    ax.set_title(f"{domain}: top features ({os.path.basename(model_path)})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_feature_importance.png"), dpi=130)
    if not show:
        plt.close(fig)

    # --- ROC / PR (session-level, test split)
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    te = feats["client_id"].isin(cl.loc[cl.split == "test", "client_id"])
    y_te = y[te].to_numpy()
    s_te = scores[te].to_numpy()
    if y_te.sum() > 0 and y_te.sum() < len(y_te):
        fpr_v, tpr_v, _ = roc_curve(y_te, s_te)
        prec, rec, _ = precision_recall_curve(y_te, s_te)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].plot(fpr_v, tpr_v, lw=2, label=f"AUC={auc(fpr_v, tpr_v):.3f}")
        ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax[0].set_xlabel("false positive rate")
        ax[0].set_ylabel("true positive rate")
        ax[0].set_title("ROC (test sessions, attack-active label)")
        ax[0].legend(loc="lower right")
        ax[1].plot(rec, prec, lw=2, label=f"AUC={auc(rec, prec):.3f}")
        ax[1].set_xlabel("recall")
        ax[1].set_ylabel("precision")
        ax[1].set_title("Precision–recall (test sessions)")
        ax[1].legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_roc_pr.png"), dpi=130)
        if not show:
            plt.close(fig)

    # --- calibrated threshold on validation non-attack max scores
    cm = cl.set_index("client_id")
    mx = _per_client_max(scores, feats)
    val_ids = cm.index[(cm.split == "val") & (~cm.is_attack)]
    val_mx = mx.reindex(val_ids).dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(val_mx, bins=40, color="gray", alpha=0.75, edgecolor="white")
    ax.axvline(thr, color="crimson", lw=2, label=f"alert threshold = {thr:.4f}")
    ax.set_xlabel("max smoothed score per client (validation, non-attack)")
    ax.set_ylabel("count")
    ax.set_title(f"{domain}: threshold calibration (~{art.get('fpr', fpr):.0%} val FA budget)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_threshold_calibration.png"), dpi=130)
    if not show:
        plt.close(fig)

    # --- score by episode (test clients, max score)
    te_ids = cm.index[cm.split == "test"]
    ep = cm.loc[te_ids, "episode"]
    box_df = pd.DataFrame({"episode": ep, "max_score": mx.reindex(te_ids).values})
    order = [e for e in box_df["episode"].value_counts().index if pd.notna(e)]
    fig, ax = plt.subplots(figsize=(12, 5))
    data = [box_df.loc[box_df.episode == e, "max_score"].dropna().values for e in order]
    ax.boxplot(data, vert=True)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=30, ha="right")
    ax.axhline(thr, color="crimson", ls="--", lw=1.2, label="alert threshold")
    ax.set_ylabel("max smoothed alert score")
    ax.set_title(f"{domain}: score distribution by episode (test entities)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_scores_by_episode.png"), dpi=130)
    if not show:
        plt.close(fig)

    # --- detection bar chart for this saved model
    det = _detection_summary(scores, feats, cl, thr)
    det.to_csv(os.path.join(out_dir, "model_detection_summary.csv"), index=False)
    atk = det[~det.episode.str.contains("non-attack", case=False, na=False)]
    if len(atk):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(atk["episode"], atk["detect_before_cashout"], color="teal")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("fraction detected before cash-out")
        ax.set_title(f"{domain}: saved model on synthetic test benchmark")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_detection.png"), dpi=130)
        if not show:
            plt.close(fig)

    # --- kinematics examples + score timelines
    plot_examples(feats, cl, os.path.join(out_dir, "fig_kinematics_examples.png"), dom)

    te_clients = cl[cl.split == "test"]
    picks = []
    for ep in ("takeover_slow", "takeover_adaptive", "life_event", "benign"):
        sub = te_clients[te_clients.episode == ep]
        if len(sub):
            picks.append(sub.iloc[0])
    if len(picks) < 4:
        picks = picks + [te_clients.iloc[i] for i in range(min(4 - len(picks), len(te_clients)))]
    n = min(4, len(picks))
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.4 * n), sharex=False)
    if n == 1:
        axes = [axes]
    for ax, row in zip(axes, picks[:n]):
        cid = row.client_id
        g = feats[feats.client_id == cid]
        ax.plot(g.t, scores.loc[g.index], lw=1.4, color="C0", label="smoothed score")
        ax.axhline(thr, color="crimson", ls="--", lw=1, label="threshold")
        if row.is_attack:
            ax.axvspan(row.onset, row.cashout, color="red", alpha=0.12, label="attack window")
        ax.set_ylabel("score")
        ax.set_title(f"{row.episode} — {cid}")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("day")
    fig.suptitle(f"{domain}: alert score over time (examples)", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_score_timelines.png"), dpi=130)
    if not show:
        plt.close(fig)

    meta = pd.DataFrame(
        [
            dict(
                model_path=os.path.abspath(model_path),
                domain=domain,
                threshold=thr,
                n_features=len(cols),
                clients=clients,
                seed=seed,
                ewma_theta=theta,
                adaptive_cap=cap,
                sklearn=art.get("versions", {}).get("scikit-learn"),
            )
        ]
    )
    meta.to_csv(os.path.join(out_dir, "run_meta.csv"), index=False)

    summary_path = os.path.join(out_dir, "README_plots.txt")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(f"Model: {model_path}\nDomain: {domain}\nAlert threshold: {thr:.4f}\n\n")
        fh.write("PNG files:\n")
        fh.write("  fig_feature_importance.png — which kinematic / precursor features drive alerts\n")
        fh.write("  fig_roc_pr.png — ROC and PR on test sessions (attack-active labels)\n")
        fh.write("  fig_threshold_calibration.png — validation non-attack max scores vs threshold\n")
        fh.write("  fig_scores_by_episode.png — test score spread by episode type\n")
        fh.write("  fig_detection.png — fraction of test attacks caught before cash-out\n")
        fh.write("  fig_kinematics_examples.png — distance, velocity, energy trajectories\n")
        fh.write("  fig_score_timelines.png — smoothed alert score vs time for sample clients\n")

    if show:
        plt.show()

    return out_dir
