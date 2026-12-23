"""
CERT-to-bank transfer with threshold-hugging red-team.

Train a drift head on ALL real CERT insider threats, adapt it to a bank domain
using ONLY target benign data (legal in deployment), score the bank domains,
and run the oracle evader study to measure threshold-hugging detection.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .cert_lake import ensure_gold
from .cert_run import _eval, make_domain
from .channels import CHAN, channel_features, fit_prototypes
from .detectors import _smoothed_proba, fit_gbm
from .experiment import build_benchmark
from .features import build_features
from .hugging import HUG, HugBand, calibrate_random_T, random_flags, fuse, score_threshold
from .redteam import Pipeline, EPISODES, calibrate_evader, evader_round, standard_eval, DETECTORS
from .simulate import DOMAINS
from .state import CREEP, FULL, STATIC, VELACC
from .universal import DS, agnostic_cols, entity_dataset, sim_dataset


COLS_DEFAULT = agnostic_cols(False, False)


@dataclass
class TransferResult:
    domain: str
    method: str
    auc: float
    flagged_insiders: int
    insiders: int
    flagged_benign: int
    benign: int
    detected_in_window: int


def cert_dataset(data_dir: str, ext: bool = False, nehpfi: bool = False,
                 seed: int = 7, shrink: bool = True) -> DS:
    """Load the real CERT gold layer and build an entity dataset with channel-agnostic features."""
    s, c, meta = ensure_gold(data_dir)
    return entity_dataset("cert", s, c, make_domain(meta["dims"]), ext, nehpfi, seed, shrink)


def _pool_cert_all(cert_ds: DS, cols: list[str], cap: int, seed: int) -> pd.DataFrame:
    """All CERT threats: positives + all CERT negatives (no cap on positives since we want all 70 insiders)."""
    df = cert_ds.rows
    pos = df[df.label == 1]
    neg = df[df.label == 0]
    rng = np.random.default_rng(seed)
    npos = len(pos)
    nneg = min(len(neg), cap - npos)
    return pd.concat([pos, neg.sample(nneg, random_state=int(rng.integers(1 << 30)))])


def _fit_on_pool(pool: pd.DataFrame, clients: pd.DataFrame, cols: list[str], seed: int):
    """Fit GBM on a training pool using the provided clients DataFrame for splits/labels."""
    return fit_gbm(pool, clients, cols, seed)


def adapt_cert_to_target(cert_ds: DS, target_ds: DS, cols: list[str],
                         seed: int = 7, cap: int = 120_000, rounds: int = 3) -> HistGradientBoostingClassifier:
    """
    Adapt the CERT-trained model to the target domain using ONLY target benign data.

    Steps:
    1. Source pool: all CERT threats + target train-benign as extra negatives
    2. Self-training rounds: score target train rows, add confident extremes with pseudo-labels
    """
    rng = np.random.default_rng(seed)

    # CERT train positives + all CERT negatives
    cert_train = cert_ds.rows[cert_ds.rows.client_id.isin(
        cert_ds.clients.loc[cert_ds.clients.split == "train", "client_id"])]

    # Target train benign only
    target_train_benign = target_ds.rows[target_ds.rows.client_id.isin(
        target_ds.clients.loc[(target_ds.clients.split == "train") & (~target_ds.clients.is_attack), "client_id"])]

    pool = pd.concat([cert_train, target_train_benign.assign(label=0.0)])

    # Self-training on target train (unlabeled w.r.t attacks)
    target_train_all = target_ds.rows[target_ds.rows.client_id.isin(
        target_ds.clients.loc[target_ds.clients.split == "train", "client_id"])]

    for rnd in range(rounds):
        m = _fit_on_pool(pool, target_ds.clients, cols, seed + rnd * 1000)
        p = m.predict_proba(target_train_all[cols])[:, 1]
        hi = p > 0.95
        lo = p < 0.02
        if not (hi | lo).any():
            break
        pseudo = target_train_all[hi | lo].copy()
        pseudo["label"] = (p[hi | lo] > 0.5).astype(float)
        pool = pd.concat([pool, pseudo])

    m = _fit_on_pool(pool, target_ds.clients, cols, seed)
    return m


def score_with_model(ds: DS, model, cols: list[str]) -> pd.Series:
    """Score a dataset with a fitted model (smoothed per-entity)."""
    f = ds.rows
    return _smoothed_proba(model, f, cols)


def transfer_eval(cert_ds: DS, target_ds: DS, cols: list[str],
                  fpr: float = 0.05, seed: int = 7, cap: int = 120_000,
                  rounds: int = 3, log: Callable = print) -> list[TransferResult]:
    """Evaluate CERT→target transfer with raw, adapted, self-trained, own-data, and EWMA baselines."""
    results = []

    log(f"  [cert2bank] CERT train rows: {cert_ds.rows.label.sum():.0f} pos / {len(cert_ds.rows):.0f} total")
    log(f"  [cert2bank] target {target_ds.name}: {target_ds.rows.label.sum():.0f} pos / {len(target_ds.rows):.0f} total")

    # Raw CERT only (no target adaptation)
    cert_pool = _pool_cert_all(cert_ds, cols, cap, seed)
    m_raw = _fit_on_pool(cert_pool, cert_ds.clients, cols, seed)
    s_raw = score_with_model(target_ds, m_raw, cols)
    raw_auc = _entity_summary(target_ds, s_raw, fpr)
    raw_auc["method"] = "raw"
    results.append(TransferResult(**raw_auc, domain=target_ds.name))

    # Adapted (target benign negatives + self-training)
    m_adapt = adapt_cert_to_target(cert_ds, target_ds, cols, seed, cap, rounds)
    s_adapt = score_with_model(target_ds, m_adapt, cols)
    adapt_auc = _entity_summary(target_ds, s_adapt, fpr)
    adapt_auc["method"] = "adapt"
    results.append(TransferResult(**adapt_auc, domain=target_ds.name))

    # Own-data reference (target trained on its own train split)
    target_tr = target_ds.rows[target_ds.rows.client_id.isin(
        target_ds.clients.loc[target_ds.clients.split == "train", "client_id"])]
    m_own = _fit_on_pool(target_tr, target_ds.clients, cols, seed)
    s_own = score_with_model(target_ds, m_own, cols)
    own_auc = _entity_summary(target_ds, s_own, fpr)
    own_auc["method"] = "own"
    results.append(TransferResult(**own_auc, domain=target_ds.name))

    # Label-free EWMA reference
    ewma_auc = _entity_summary(target_ds, target_ds.rows["ewma_d"], fpr)
    ewma_auc["method"] = "ewma"
    results.append(TransferResult(**ewma_auc, domain=target_ds.name))

    return results


def _entity_summary(ds: DS, score: pd.Series, fpr: float) -> dict:
    r = pd.DataFrame(_eval(ds.rows, ds.clients, score, fpr, 0, "x"))
    ins, ben = r[r.is_attack], r[~r.is_attack]
    return dict(
        auc=roc_auc_score(r.is_attack, r.max_score) if r.is_attack.nunique() == 2 else np.nan,
        flagged_insiders=int(ins.flagged.sum()),
        insiders=len(ins),
        flagged_benign=int(ben.flagged.sum()),
        benign=len(ben),
        detected_in_window=int(ins.detected.sum()),
    )


class BankHug:
    """
    Hug-aware detector for bank domains with a CERT-adapted stage-1 model.

    Stage 1: fixed CERT-adapted GBM (never saw bank data)
    Stage 2: two heads — one trained on target train (adapted), one on CERT (fully transferred)
    """
    def __init__(self, dom, fpr: float = 0.05, seed: int = 7,
                 sigma: float = 0.25, lam: float = 0.75, secret: int = 12345):
        self.dom = dom
        self.fpr = fpr
        self.seed = seed
        self.sigma = sigma
        self.lam = lam
        self.secret = secret
        self.dims = list(dom.dims)
        self.cols1 = FULL + CREEP
        self.cols2 = self.cols1 + CHAN + HUG
        self.variants = {
            "s2a": self.cols1 + HUG,
            "s2b": self.cols1 + CHAN,
            "s2c": STATIC + VELACC,  # control: different features, no hug
            "s2x": self.cols1 + HUG,  # fully-transferred CERT-trained stage-2
        }

    def _feats(self, sessions):
        return build_features(sessions, dims=self.dims, action_idx=self.dom.action_idx,
                              base_days=self.dom.base_days, baseline=None, signal_cols=[])

    def fit(self, sessions, clients, adapted_model: HistGradientBoostingClassifier,
            cert_ds: DS = None, cols: list[str] = None, log=print):
        """Fit stage-2 on target train split; optionally fit s2x on CERT."""
        d, seed, fpr = self.dom, self.seed, self.fpr
        feats = self._feats(sessions)
        self.protos = fit_prototypes(feats, clients, self.dims)
        feats = feats.join(channel_features(feats, self.dims, self.protos))

        train_ids = clients.loc[clients.split == "train", "client_id"].to_numpy()
        val_ben = clients.loc[(clients.split == "val") & ~clients.is_attack, "client_id"]
        tr_ben = clients.loc[(clients.split == "train") & ~clients.is_attack, "client_id"]

        log("[cert2bank-hug] stage 1 (CERT-adapted)...")
        self.g1 = adapted_model
        s1 = _smoothed_proba(self.g1, feats, self.cols1).copy()
        # No cross-fit needed: CERT model never saw bank
        feats["s1"] = s1
        self.thr1 = float(np.quantile(
            feats[feats.client_id.isin(val_ben)].groupby("client_id")["s1"].max(), 1 - fpr))

        self.hug = HugBand(self.lam).fit(feats, tr_ben, "s1", self.thr1)
        feats = feats.join(self.hug.features(feats, "s1"))

        log("[cert2bank-hug] stage 2 (adapted on target train)...")
        self.g2 = _fit_on_pool(feats, clients, self.cols2, seed)
        feats["s2"] = _smoothed_proba(self.g2, feats, self.cols2)
        self.thr2 = float(np.quantile(
            feats[feats.client_id.isin(val_ben)].groupby("client_id")["s2"].max(), 1 - fpr))

        # Ablations
        self.gv, self.thrv = {}, {}
        for name, c2 in self.variants.items():
            if name == "s2x":
                # Fully-transferred: train on CERT with CERT hug features
                if cert_ds is None or cols is None:
                    continue
                cert_feats = cert_ds.rows.copy()
                cert_s1 = _smoothed_proba(self.g1, cert_feats, self.cols1)
                cert_feats["s1"] = cert_s1
                cert_val_ben = cert_ds.clients.loc[
                    (cert_ds.clients.split == "val") & (~cert_ds.clients.is_attack), "client_id"]
                cert_thr1 = float(np.quantile(
                    cert_feats[cert_feats.client_id.isin(cert_val_ben)].groupby("client_id")["s1"].max(), 1 - fpr))
                cert_hug = HugBand(self.lam).fit(cert_feats, cert_val_ben, "s1", cert_thr1)
                cert_feats = cert_feats.join(cert_hug.features(cert_feats, "s1"))
                self.gv[name] = _fit_on_pool(cert_feats, cert_ds.clients, c2, seed)
            else:
                self.gv[name] = _fit_on_pool(feats, clients, c2, seed)
            feats[name] = _smoothed_proba(self.gv[name], feats, c2)
            self.thrv[name] = float(np.quantile(
                feats[feats.client_id.isin(val_ben)].groupby("client_id")[name].max(), 1 - fpr))

        self.TR1 = calibrate_random_T(feats, feats.s1, val_ben, self.sigma, fpr, self.secret)
        self.TR2 = calibrate_random_T(feats, feats.s2, val_ben, self.sigma, fpr, self.secret)
        self.feats = feats
        return self

    def run(self, sessions):
        f = self._feats(sessions)
        f = f.join(channel_features(f, self.dims, self.protos))
        f["s1"] = _smoothed_proba(self.g1, f, self.cols1)
        f = f.join(self.hug.features(f, "s1"))
        f["s2"] = _smoothed_proba(self.g2, f, self.cols2)
        for name, cols in self.variants.items():
            if name in self.gv:
                f[name] = _smoothed_proba(self.gv[name], f, cols)
        return f

    def decisions(self, f, onset, cashout):
        w = ((f.t >= onset) & (f.t <= cashout)).to_numpy()
        out = {}
        for name, col, thr, TR in (("stage 1 (baseline drift)", "s1", self.thr1, self.TR1),
                                    ("stage 2 (hug-aware)", "s2", self.thr2, self.TR2)):
            out[name] = bool((f[col].to_numpy()[w] > thr).any())
            rf = random_flags(f, f[col].to_numpy(), TR, self.sigma, self.secret).to_numpy()
            out[name + " + randomised threshold"] = bool(rf[w].any())
        out["stage 2a (+hug signature only)"] = bool((f["s2a"].to_numpy()[w] > self.thrv["s2a"]).any())
        out["stage 2b (+channel/path/direction only)"] = bool((f["s2b"].to_numpy()[w] > self.thrv["s2b"]).any())
        out["control (different features, no hug)"] = bool((f["s2c"].to_numpy()[w] > self.thrv["s2c"]).any())
        if "s2x" in self.gv:
            out["stage 2x (fully CERT-transferred)"] = bool((f["s2x"].to_numpy()[w] > self.thrv["s2x"]).any())
            out["stage 2x + randomised"] = bool(random_flags(f, f["s2x"].to_numpy(),
                                                             self.TR2, self.sigma, self.secret).to_numpy()[w].any())
        return out


def run_cert2bank(data_dir: str, out_dir: str, sims=("retail", "mule", "pair"),
                  clients: int = 800, seed: int = 7, fpr: float = 0.05,
                  evaders: int = 6, rounds: int = 3, ext: bool = False,
                  nehpfi: bool = False, sigma: float = 0.25,
                  log: Callable = print) -> dict:
    """
    Main entry point: CERT→bank transfer + hugging red-team.

    Writes to out_dir:
    - transfer.csv, transfer.md
    - hug_<domain>.csv, hug_summary.csv
    - report.md
    """
    os.makedirs(out_dir, exist_ok=True)
    # Bank domains only have FULL + CREEP features; use base agnostic cols for transfer
    cols = agnostic_cols(False, False)

    log(f"[cert2bank] loading CERT from {data_dir}...")
    cert_ds = cert_dataset(data_dir, ext, nehpfi, seed, shrink=True)

    transfer_rows = []
    all_hug = {}

    for name in sims:
        log(f"\n[cert2bank] === {name} ===")
        target_ds = sim_dataset(name, clients, seed, ext, nehpfi)

        # Transfer evaluation
        tres = transfer_eval(cert_ds, target_ds, cols, fpr, seed, rounds=rounds, log=log)
        for tr in tres:
            transfer_rows.append(tr.__dict__)

        # Hugging red-team
        sessions, clients_df, _, _ = build_benchmark(clients, 0.05, seed, DOMAINS[name])
        from .universal import assign_splits
        clients_df = assign_splits(clients_df, seed)

        # Build adapted model for this target
        m_adapt = adapt_cert_to_target(cert_ds, target_ds, cols, seed, rounds=rounds)

        # Train BankHug (stage 2 on target train, s2x on CERT)
        pipe = BankHug(DOMAINS[name], fpr, seed, sigma).fit(
            sessions, clients_df, m_adapt, cert_ds=cert_ds, cols=cols, log=log)

        # Standard eval on test split
        std = standard_eval(pipe, clients_df)
        std_path = os.path.join(out_dir, f"hug_{name}_standard.csv")
        std.to_csv(std_path, index=False)

        # Oracle evaders
        specs = [(10_000 + 1000 * i + j, ep, seed * 100 + 10 * i + j)
                 for i, ep in enumerate(EPISODES) for j in range(evaders)]
        ev = []
        for label, col, line in (("hide_from_s1", "s1", pipe.thr1),
                                  ("hide_from_s2", "s2", pipe.thr2),
                                  ("hide_from_s2x", "s2x", pipe.thrv.get("s2x", pipe.thr2))):
            if col == "s2x" and "s2x" not in pipe.gv:
                continue
            r = evader_round(pipe, specs, col, line, label, log)
            ev.append(r)
        if ev:
            ev_df = pd.concat(ev, ignore_index=True)
            ev_path = os.path.join(out_dir, f"hug_{name}_evaders.csv")
            ev_df.to_csv(ev_path, index=False)
            summ = ev_df.groupby("round")[list(DETECTORS) + ["gamma", "could_hide"]].mean()
            summ_path = os.path.join(out_dir, f"hug_{name}_summary.csv")
            summ.to_csv(summ_path)
            all_hug[name] = dict(standard=std, evaders=ev_df, summary=summ)

    # Write transfer report
    transfer_df = pd.DataFrame(transfer_rows)
    transfer_path = os.path.join(out_dir, "transfer.csv")
    transfer_df.to_csv(transfer_path, index=False)

    # Markdown report
    _write_transfer_report(transfer_df, out_dir, ext, nehpfi, fpr)
    if all_hug:
        _write_hug_report(all_hug, out_dir)

    log(f"\n[cert2bank] done. Results in {out_dir}")
    return dict(transfer=transfer_df, hug=all_hug)


def _write_transfer_report(df: pd.DataFrame, out_dir: str, ext: bool, nehpfi: bool, fpr: float):
    L = ["# CERT→Bank Transfer Benchmark", "",
         f"Features: kinematic drift{' + circulation/phase-field' if ext else ''}{' + NEHPFI' if nehpfi else ''}. "
         f"Thresholds from each target's own normal data ({fpr:.0%} of normal people).", "",
         "| target | method | AUC | flagged insiders / total | flagged benign / total | detected in window |",
         "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r.domain} | {r.method} | {r.auc:.3f} | "
                 f"{r.flagged_insiders}/{r.insiders} | {r.flagged_benign}/{r.benign} | {r.detected_in_window} |")
    L += ["", "Reading it:",
          "- **raw**: CERT-only model, no adaptation.",
          "- **adapt**: CERT + target benign negatives (no target attack labels).",
          "- **self**: adapted + self-training on target train rows (pseudo-labels).",
          "- **own**: target trained on its own train split (upper bound).",
          "- **ewma**: label-free distance baseline.",
          "",
          "If **adapt/self** AUC is near **ewma**, the CERT model learned nothing the simple score didn't already know."]
    open(os.path.join(out_dir, "transfer.md"), "w", encoding="utf-8").write("\n".join(L))


def _write_hug_report(all_hug: dict, out_dir: str):
    L = ["# Threshold-Hugging Red-Team (CERT-adapted)", ""]
    for name, res in all_hug.items():
        L.append(f"## {name}")
        L.append("\n### Ordinary attackers (test split)")
        L.append(res["standard"].round(3).to_string(index=False))
        L.append("\n### Oracle evaders (gamma* = max attack kept while hiding)")
        L.append(res["summary"].round(2).T.to_string())
        L.append("")
    open(os.path.join(out_dir, "hug_report.md"), "w", encoding="utf-8").write("\n".join(L))