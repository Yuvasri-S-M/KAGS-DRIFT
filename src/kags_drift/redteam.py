"""
Red-team study for threshold hugging.

Pipeline: stage 1 = the usual behaviour-drift GBM (its alarm line is the thing an attacker tries to hug); stage 2 = the same
GBM plus channel / path / direction features plus the hugging signature computed on stage 1's score (stage 1 is cross-fitted on
the training entities, so stage 2 never trains on stage-1 scores it has overfit). Both can also use a randomised threshold.

Attacker: an ORACLE evader that knows the detector and its alarm line. For each evader it regenerates the same takeover with a
displacement scale gamma and bisects for the largest gamma whose score stays under 0.98 * line during the attack. That is the
strongest hider short of a custom gradient attack, and it hugs the line by construction. Reported per detector:
  detected  share of evaders still caught     gamma*  how much of the intended displacement the evader can still use
A lower gamma* against a detector means the evader had to give up more of its attack to hide (the cost of staying hidden).
Behaviour channels only (no precursor signals): the question here is evasion of the drift detector itself.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .channels import CHAN, channel_features, fit_prototypes
from .detectors import _smoothed_proba, fit_gbm
from .features import build_features
from .hugging import HUG, HugBand, calibrate_random_T, random_flags
from .simulate import DOMAINS, make_benchmark, simulate_client
from .state import CREEP, FULL, STATIC, VELACC
from .urgency import fit_type_head, fit_urgency, type_report, urgency_report

EPISODES = ("takeover_abrupt", "takeover_slow", "takeover_adaptive")


class Pipeline:
    def __init__(self, dom, fpr=0.05, seed=7, sigma=0.25, lam=0.75, secret=12345):
        self.dom, self.fpr, self.seed, self.sigma, self.lam, self.secret = dom, fpr, seed, sigma, lam, secret
        self.dims = list(dom.dims)
        self.cols1 = FULL + CREEP
        self.cols2 = self.cols1 + CHAN + HUG
        self.variants = {"s2a": self.cols1 + HUG, "s2b": self.cols1 + CHAN,        # ablations of stage 2
                         "s2c": STATIC + VELACC}                                     # CONTROL: a different detector, no hugging features

    def _feats(self, sessions):
        return build_features(sessions, dims=self.dims, action_idx=self.dom.action_idx, base_days=self.dom.base_days,
                              baseline=None, signal_cols=[])

    def fit(self, sessions, clients, log=print):
        _d, seed, fpr = self.dom, self.seed, self.fpr
        feats = self._feats(sessions)
        self.protos = fit_prototypes(feats, clients, self.dims)
        feats = feats.join(channel_features(feats, self.dims, self.protos))
        train_ids = clients.loc[clients.split == "train", "client_id"].to_numpy()
        val_ben = clients.loc[(clients.split == "val") & ~clients.is_attack, "client_id"]
        tr_ben = clients.loc[(clients.split == "train") & ~clients.is_attack, "client_id"]
        log("[hug] stage 1 ...")
        self.g1 = fit_gbm(feats, clients, self.cols1, seed)
        s1 = _smoothed_proba(self.g1, feats, self.cols1).copy()
        for tr_i, te_i in KFold(3, shuffle=True, random_state=seed).split(train_ids):      # cross-fit train entities
            c2 = clients.copy()
            c2.loc[c2.client_id.isin(train_ids[te_i]), "split"] = "heldout"
            g = fit_gbm(feats, c2, self.cols1, seed)
            m = feats.client_id.isin(train_ids[te_i]).to_numpy()
            s1[m] = _smoothed_proba(g, feats[m], self.cols1).to_numpy()
        feats["s1"] = s1
        self.thr1 = float(np.quantile(feats[feats.client_id.isin(val_ben)].groupby("client_id")["s1"].max(), 1 - fpr))
        self.hug = HugBand(self.lam).fit(feats, tr_ben, "s1", self.thr1)
        feats = feats.join(self.hug.features(feats, "s1"))
        log("[hug] stage 2 ...")
        self.g2 = fit_gbm(feats, clients, self.cols2, seed)
        feats["s2"] = _smoothed_proba(self.g2, feats, self.cols2)
        self.thr2 = float(np.quantile(feats[feats.client_id.isin(val_ben)].groupby("client_id")["s2"].max(), 1 - fpr))
        self.gv, self.thrv = {}, {}
        for name, cols in self.variants.items():
            self.gv[name] = fit_gbm(feats, clients, cols, seed)
            feats[name] = _smoothed_proba(self.gv[name], feats, cols)
            self.thrv[name] = float(np.quantile(feats[feats.client_id.isin(val_ben)].groupby("client_id")[name].max(), 1 - fpr))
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
            f[name] = _smoothed_proba(self.gv[name], f, cols)
        return f

    def decisions(self, f, onset, cashout):
        """Which detectors alarm during [onset, cashout] for the entities in f."""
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
        return out


DETECTORS = ("stage 1 (baseline drift)", "stage 1 (baseline drift) + randomised threshold",
             "stage 2a (+hug signature only)", "stage 2b (+channel/path/direction only)", "control (different features, no hug)",
             "stage 2 (hug-aware)", "stage 2 (hug-aware) + randomised threshold")


def _gen(dom, cid, episode, seed, gamma):
    rng = np.random.default_rng([seed, cid])
    return simulate_client(cid, episode, rng, adaptive_cap=1.8, dom=dom, aux_seed=[seed, cid], delta_scale=gamma)


def calibrate_evader(pipe, cid, episode, seed, col, line, margin=0.98, iters=6):
    """Largest displacement scale whose window-max score stays under margin*line."""
    dom = pipe.dom

    def trial(g):
        df, meta = _gen(dom, cid, episode, seed, g)
        f = pipe.run(df)
        w = (f.t >= meta["onset"]) & (f.t <= meta["cashout"])
        mx = float(f.loc[w, col].max()) if w.any() else -np.inf
        return mx < margin * line, f, meta
    ok, f, meta = trial(1.0)
    if ok:
        return 1.0, f, meta, True
    lo, hi = 0.05, 1.0
    ok, f_lo, m_lo = trial(lo)
    if not ok:
        return lo, f_lo, m_lo, False                 # cannot hide even at 5% of the attack
    best = (f_lo, m_lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok, f, meta = trial(mid)
        if ok:
            lo, best = mid, (f, meta)
        else:
            hi = mid
    return lo, best[0], best[1], True


def evader_round(pipe, specs, col, line, label, log=print, cache=None):
    if cache and os.path.exists(cache):
        r = pd.read_csv(cache)
        log(f"[hug] {label}: loaded from cache")
        return r
    rows = []
    for cid, ep, seed in specs:
        g, f, meta, hid = calibrate_evader(pipe, cid, ep, seed, col, line)
        dec = pipe.decisions(f, meta["onset"], meta["cashout"])
        rows.append(dict(round=label, episode=ep, cid=cid, gamma=g, could_hide=hid, **dec))
    r = pd.DataFrame(rows)
    log(f"[hug] {label}: mean gamma* {r.gamma.mean():.2f}, hid {int(r.could_hide.sum())}/{len(r)}")
    if cache:
        r.to_csv(cache, index=False)
    return r


def standard_eval(pipe, clients):
    f, cm = pipe.feats, clients.set_index("client_id")
    rows = {n: dict(det=0, n_att=0, fa=0, n_ben=0) for n in DETECTORS}
    for cid, g in f[f.client_id.isin(cm.index[cm.split == "test"])].groupby("client_id"):
        r = cm.loc[cid]
        if r.is_attack:
            dec = pipe.decisions(g, r.onset, r.cashout)
        else:
            dec = pipe.decisions(g, -np.inf, np.inf)
        for n in DETECTORS:
            if r.is_attack:
                rows[n]["det"] += dec[n]; rows[n]["n_att"] += 1
            else:
                rows[n]["fa"] += dec[n]; rows[n]["n_ben"] += 1
    return pd.DataFrame([dict(detector=n, detection=v["det"] / max(v["n_att"], 1), false_alarm=v["fa"] / max(v["n_ben"], 1),
                              attackers=v["n_att"], normal=v["n_ben"]) for n, v in rows.items()])


def run_hug(n_clients=250, seed=7, n_evaders=6, out_dir="hug_out", fpr=0.05, sigma=0.25, stage="all", log=print):
    from .universal import assign_splits
    os.makedirs(out_dir, exist_ok=True)
    dom = DOMAINS["retail"]
    pk = os.path.join(out_dir, "pipeline.pkl")
    if stage in ("fit", "all") or not os.path.exists(pk):
        sessions, clients = make_benchmark(n_clients, seed=seed, domain=dom)
        clients = assign_splits(clients, seed)
        pipe = Pipeline(dom, fpr, seed, sigma).fit(sessions, clients, log)
        pickle.dump((pipe, clients), open(pk, "wb"))
    else:
        pipe, clients = pickle.load(open(pk, "rb"))
    if stage == "fit":
        return None
    std = standard_eval(pipe, clients)
    log("\n[A] ordinary (non-hiding) attackers on the held-out test people, same false-alarm budget\n" + std.round(3).to_string(index=False))
    specs = [(10_000 + 1000 * i + j, ep, seed * 100 + 10 * i + j) for i, ep in enumerate(EPISODES) for j in range(n_evaders)]
    cp = lambda k: os.path.join(out_dir, f"round_{k}.csv")
    r1 = evader_round(pipe, specs, "s1", pipe.thr1, "evaders hide from stage 1", log, cp("1"))
    r1r = evader_round(pipe, specs, "s1", pipe.TR1, "evaders hide from stage 1's randomised line (nominal)", log, cp("1r"))
    r2 = evader_round(pipe, specs, "s2", pipe.thr2, "evaders hide from stage 2", log, cp("2"))
    ev = pd.concat([r1, r1r, r2], ignore_index=True)
    ev.to_csv(os.path.join(out_dir, "evaders.csv"), index=False)
    summ = ev.groupby("round")[list(DETECTORS)].mean()
    summ["mean_gamma_star"] = ev.groupby("round")["gamma"].mean()
    summ["could_hide"] = ev.groupby("round")["could_hide"].mean()
    log("\n[B] share of hiding attackers still caught, and how much attack they keep (gamma*)\n" + summ.round(2).T.to_string())
    f, cols = pipe.feats, pipe.cols2
    urg = urgency_report(fit_urgency(f, clients, cols, seed), f, clients, cols)
    typ = type_report(fit_type_head(f, clients, cols, seed), f, clients, cols)
    log(f"\n[C] extra heads: urgency {urg}\n    attack type {typ}")
    std.to_csv(os.path.join(out_dir, "standard_eval.csv"), index=False)
    summ.to_csv(os.path.join(out_dir, "evader_summary.csv"))
    return dict(standard=std, evaders=ev, summary=summ, urgency=urg, type=typ)
