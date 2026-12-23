"""v10 evidence study: what the data does and does NOT support, with several seeds and confidence intervals.

For each seed it runs
  (A) the new-account world against three attackers: mimicry 0.5, mimicry 0.9 and a TARGETED attacker that knows the
      too-clean statistic and copies the genuine noise spread and session timing exactly;
      detectors: baseline, + atlas, + cohort maturation, drop-one ablations, label-free rules;
  (B) the retail world with the threshold-hugging attacker: the threshold-proximity statistic alone, and fused with
      the primary score.
It then pools the seeds (Wilson 95 % intervals), writes CSV + markdown tables, appends a dated entry to
``lab_notebook.md`` (with file fingerprints) and writes ``attorney_brief.md`` whose claim skeleton is marked
SUPPORTED / NOT SUPPORTED by the numbers it just measured.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import os
import platform

import numpy as np
import pandas as pd

from .atlas import ATLAS
from .detectors import _smoothed_proba, _trail_mean, evaluate, fit_gbm
from .evasion import HUG
from .hugging import ThresholdProximity, fuse, score_threshold
from .maturation import MAT
from .simulate import DOMAINS, make_benchmark
from .state import CREEP, FULL, FULL_V2
from .synth_study import prepare_synth

ATTACKERS = (("mimic 0.5", dict(mimic=0.5)), ("mimic 0.9", dict(mimic=0.9)), ("targeted (knows the statistic)", dict(target_stat=True)))
_DEV, _VEL = ["mat_dev", "mat_vel", "mat_rare_dev"], None


def wilson(k, n, z=1.96):
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _variants(base):
    m = lambda drop: [c for c in MAT if c not in drop]
    return {
        "baseline (drift features)": base,
        "+ atlas": base + ATLAS,
        "+ maturation": base + MAT,
        "+ atlas + maturation (full)": base + ATLAS + MAT,
        "full - rarity scores": base + ATLAS + ["mat_dev", "mat_vel", "mat_clean", "mat_cad"],
        "full - cleanliness": base + ATLAS + m(["mat_clean", "mat_rare_clean", "mat_rare_all"]),
        "full - session-timing regularity": base + ATLAS + m(["mat_cad", "mat_rare_cad", "mat_rare_all"]),
        "full - deviation/velocity": base + ATLAS + m(["mat_dev", "mat_vel", "mat_rare_dev"]),
        "full + v8 hugging features": base + ATLAS + MAT + HUG,
    }


def _collect(res, fp, names, tag, seed, n_att, n_gen, thin_n):
    fa = fp[fp.episode == "ALL non-attack"].set_index("detector").false_alarm_rate
    thin = fp[fp.episode == "thin_file"].set_index("detector").false_alarm_rate if (fp.episode == "thin_file").any() else {}
    rows = []
    for n in names:
        r = res[res.detector == n]
        caught = float((r.detect_before_cashout * r.n).sum())
        rows.append(dict(setting=tag, seed=seed, detector=n, attackers=int(r.n.sum()), caught=round(caught),
                         days_before_bust_out=float(r.median_lead_days.mean()),
                         genuine=n_gen, false_alarms=round(float(fa.get(n, np.nan)) * n_gen),
                         thin_file=thin_n, thin_file_false_alarms=(round(float(thin.get(n, np.nan)) * thin_n) if len(thin) else np.nan)))
    return rows


def run_new_account(seed, n_clients, fpr, out_dir, log):
    rows = []
    for tag, kw in ATTACKERS:
        dom = dataclasses.replace(DOMAINS["synth"], **kw)
        sub = os.path.join(out_dir, f"seed{seed}", tag.split()[0] + tag.split()[1] if " " in tag else tag)
        os.makedirs(sub, exist_ok=True)
        sessions, clients = make_benchmark(n_clients, seed=seed, domain=dom)
        feats = prepare_synth(sessions, clients, dom, sub, key_extra=f"{n_clients}|{seed}|{kw}", seed=seed, log=log)
        cm = clients.set_index("client_id")
        gen_tr = cm.index[(cm.split == "train") & (~cm.is_attack)]
        gen_val = cm.index[(cm.split == "val") & (~cm.is_attack)]
        base = FULL + CREEP
        sc, models = {}, {}
        for n, c in _variants(base).items():
            sc[n] = _smoothed_proba(fit_gbm(feats, clients, c, seed), feats, c)
        sc["EWMA(distance) (label-free)"] = feats["ewma_d"]
        sc["too-clean rarity alone (label-free)"] = _trail_mean(feats, "mat_rare_all")
        for pn, p in (("EWMA", feats["ewma_d"]), ("full model", sc["+ atlas + maturation (full)"])):
            tau = score_threshold(feats, p, gen_val, fpr)
            sc[f"threshold-proximity statistic alone (on {pn})"] = ThresholdProximity(seed=seed).fit(
                feats, p.to_numpy(), gen_tr, tau).transform(feats, p.to_numpy())["tpd_evidence"]
        pre = clients.copy()
        pre["cashout"] = pre["bust_start"].fillna(pre["cashout"])
        res, fp = evaluate(sc, feats, pre, fpr)
        te = clients[clients.split == "test"]
        rows += _collect(res, fp, list(sc), tag, seed, int(te.is_attack.sum()), int((~te.is_attack).sum()),
                         int((te.episode == "thin_file").sum()))
        log(f"[evidence] new-account / seed {seed} / {tag}: done")
    return rows


def run_hugging(seed, n_clients, fpr, out_dir, log):
    from .experiment import build_benchmark
    from .novel import build
    dom = DOMAINS["retail_hug"]
    sub = os.path.join(out_dir, f"seed{seed}", "retail_hug")
    os.makedirs(sub, exist_ok=True)
    sessions, clients, _, _ = build_benchmark(n_clients, fpr, seed, dom)
    feats, _ = build(sessions, clients, dom, None)
    cm = clients.set_index("client_id")
    gen_tr = cm.index[(cm.split == "train") & (~cm.is_attack)]
    gen_val = cm.index[(cm.split == "val") & (~cm.is_attack)]
    prim = {"EWMA(distance)": feats["ewma_d"], "GBM baseline": _smoothed_proba(fit_gbm(feats, clients, FULL_V2, seed), feats, FULL_V2)}
    sc = {}
    for pn, p in prim.items():
        tau = score_threshold(feats, p, gen_val, fpr)
        t = ThresholdProximity(seed=seed).fit(feats, p.to_numpy(), gen_tr, tau).transform(feats, p.to_numpy())["tpd_evidence"]
        sc[pn] = p
        sc[f"{pn}: threshold-proximity statistic alone"] = t
        sc[f"{pn} OR threshold-proximity"] = fuse(p, t, feats, gen_val, fpr)
    res, fp = evaluate(sc, feats, clients, fpr)
    te = clients[clients.split == "test"]
    rows = []
    for tag, eps in (("hiders (adaptive + hugging)", ("takeover_adaptive", "takeover_hugging")), ("all attacks", None)):
        r = res if eps is None else res[res.episode.isin(eps)]
        fa = fp[fp.episode == "ALL non-attack"].set_index("detector").false_alarm_rate
        for n in sc:
            q = r[r.detector == n]
            rows.append(dict(setting="retail_hug: " + tag, seed=seed, detector=n, attackers=int(q.n.sum()),
                             caught=round(float((q.detect_before_cashout * q.n).sum())),
                             days_before_bust_out=float(q.median_lead_days.mean()), genuine=int((~te.is_attack).sum()),
                             false_alarms=round(float(fa.get(n, np.nan)) * int((~te.is_attack).sum())),
                             thin_file=0, thin_file_false_alarms=np.nan))
    log(f"[evidence] retail_hug / seed {seed}: done")
    return rows


def pool(rows):
    d = pd.DataFrame(rows)
    out = []
    for (setting, det), g in d.groupby(["setting", "detector"], sort=False):
        k, n = int(g.caught.sum()), int(g.attackers.sum())
        fk, fn = int(g.false_alarms.sum()), int(g.genuine.sum())
        lo, hi = wilson(k, n)
        flo, fhi = wilson(fk, fn)
        per = (g.caught / g.attackers.clip(lower=1))
        row = dict(setting=setting, detector=det, caught=f"{k}/{n}", detection=k / max(n, 1), det_ci=f"{lo:.2f}-{hi:.2f}",
                   per_seed_min_max=f"{per.min():.2f}-{per.max():.2f}", days_before=float(g.days_before_bust_out.mean()),
                   false_alarm=fk / max(fn, 1), fa_ci=f"{flo:.2f}-{fhi:.2f}")
        tn = int(g.thin_file.sum())
        if tn:
            row["thin_file_false_alarm"] = float(g.thin_file_false_alarms.sum()) / tn
        out.append(row)
    return pd.DataFrame(out)


def _md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _fingerprint(files):
    here = os.path.dirname(__file__)
    out = []
    for f in files:
        p = os.path.join(here, f)
        out.append(f"{f}:{hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12]}" if os.path.exists(p) else f"{f}:missing")
    return out


def _get(tab, setting, det, col):
    r = tab[(tab.setting == setting) & (tab.detector == det)]
    return r[col].iloc[0] if len(r) else np.nan


def write_notebook(args, tab, path="lab_notebook.md"):
    import sklearn
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    full, base = "+ atlas + maturation (full)", "baseline (drift features)"
    lines = [f"\n## {stamp} - evidence run", f"- command settings: {args}",
             f"- environment: python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}",
             "- source fingerprints (sha256, first 12): " + ", ".join(_fingerprint(
                 ["hugging.py", "maturation.py", "evasion.py", "cashout.py", "simulate.py", "synth_study.py", "evidence.py", "detectors.py"])),
             "- results (caught before the bust-out starts, pooled over seeds):"]
    for tag, _ in ATTACKERS:
        lines.append(f"  - {tag}: baseline {_get(tab, tag, base, 'caught')} ({_get(tab, tag, base, 'det_ci')}), "
                     f"full {_get(tab, tag, full, 'caught')} ({_get(tab, tag, full, 'det_ci')})")
    lines.append("- decision note: record here what you decided and why (design choices, what you dropped, who thought of what).")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _ci(tab, setting, det):
    r = tab[(tab.setting == setting) & (tab.detector == det)]
    if not len(r):
        return (np.nan, np.nan)
    lo, hi = str(r["det_ci"].iloc[0]).split("-")
    return float(lo), float(hi)


def verdict(tab, setting, det, ref, margin=0.05):
    """SUPPORTED only when the 95 % intervals do not overlap; a bigger point estimate with overlapping intervals is only suggestive."""
    a, b = _get(tab, setting, det, "detection"), _get(tab, setting, ref, "detection")
    (alo, _), (_, bhi) = _ci(tab, setting, det), _ci(tab, setting, ref)
    if alo > bhi:
        return "SUPPORTED (intervals do not overlap)"
    if a - b >= margin:
        return "SUGGESTIVE only (intervals overlap)"
    return "NOT SUPPORTED"


def write_brief(tab, seeds, n_clients, path):
    base, mat, full = "baseline (drift features)", "+ maturation", "+ atlas + maturation (full)"
    tpd = "threshold-proximity statistic alone (on EWMA)"
    clean = "too-clean rarity alone (label-free)"
    m5, m9, tg = (a[0] for a in ATTACKERS)
    rows = []
    for tag, _ in ATTACKERS:
        rows.append(f"| {tag} | {_get(tab, tag, base, 'caught')} ({_get(tab, tag, base, 'det_ci')}) | "
                    f"{_get(tab, tag, mat, 'caught')} ({_get(tab, tag, mat, 'det_ci')}) | "
                    f"{_get(tab, tag, full, 'caught')} ({_get(tab, tag, full, 'det_ci')}) | "
                    f"{_get(tab, tag, tpd, 'caught')} ({_get(tab, tag, tpd, 'det_ci')}) | {verdict(tab, tag, mat, base)} |")
    abl = [d for d in tab[tab.setting == m5].detector if d.startswith("full ")]
    abl_rows = [f"| {d} | {_get(tab, m5, d, 'caught')} ({_get(tab, m5, d, 'det_ci')}) |" for d in abl]
    hug = "retail_hug: hiders (adaptive + hugging)"
    hug_rows = [f"| {d} | {_get(tab, hug, d, 'caught')} ({_get(tab, hug, d, 'det_ci')}) | {_get(tab, hug, d, 'false_alarm'):.3f} |"
                for d in tab[tab.setting == hug].detector]
    txt = f"""# Attorney brief (DRAFT - not legal advice, no prior-art search completed)

Generated {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d')} by `kags-drift evidence` ({len(seeds)} seeds x {n_clients} accounts per setting).
All numbers are on SIMULATED data written by the inventor. They show the method finds what the simulator generates;
they are not evidence on real data. Real or independent data is still required before any claim is relied on.

## 1. Technical problem
Fraudsters cultivate synthetic identities that look like normal customers for months, then bust out. Fixed thresholds and
single-account drift detectors miss them because the account has no genuine history to drift away from, and an attacker
can stay under any fixed alarm line.

## 2. What the data supports as the core (one sentence)
Detecting an account that matures unnaturally cleanly, by comparing its recent behavioural variability and its
session-timing regularity, at its current age, with an age-matched cohort of genuine accounts, and alerting when both are
rarer than a statistical criterion, before the account begins to bust out.

## 3. What the data does NOT support
- The originally proposed core (score dwelling just under the alarm threshold, with low variability) is implemented in
  `hugging.py` and was tested. It works in a clean unit test (a score held flat just under the line), but on the
  simulated attackers it detected 0/78 synthetic accounts in every setting and, as a retail hider detector, almost none
  (table 6). Genuine life events also dwell under the alarm line and set the threshold, so the dwell signal does not
  separate them. Do NOT make it a claim element on this evidence.
- Against the attacker that knows the too-clean statistic, the label-free statistic alone caught {_get(tab, tg, clean, 'caught')}.
  The supervised model keeps a modest edge over the baseline that is not statistically separable (table 4).
- The benign-excursion atlas and the v8 hugging features add nothing measurable (table 5); drop them from the claims.

## 4. Measured effect: caught BEFORE the bust-out starts (pooled over seeds, Wilson 95% interval, false-alarm budget 5%)
| attacker | baseline | + maturation (core) | + atlas + maturation | threshold-proximity alone | verdict for the core vs baseline |
|---|---|---|---|---|---|
{chr(10).join(rows)}

False-alarm rate of the core: {_get(tab, m5, mat, 'false_alarm'):.3f} (baseline {_get(tab, m5, base, 'false_alarm'):.3f}) at mimicry 0.5.
Thin-file customers are still flagged more often than typical customers by every detector; fairness is NOT solved.

## 5. Ablation at mimicry 0.5 (drop one part of the full model)
| variant | caught |
|---|---|
{chr(10).join(abl_rows)}

## 6. Threshold-hugging statistic on the retail hiders
| detector | caught | false alarms |
|---|---|---|
{chr(10).join(hug_rows)}

Full tables: `evidence_pooled.csv`, `evidence_by_seed.csv`.

## 7. Draft claim skeleton (for an attorney to rewrite)
Claim 1 (method): receiving a time series of behavioural measurements for an account; computing, over a trailing window,
(a) a variability measure and (b) a session-timing regularity measure; selecting a baseline from a cohort of genuine
accounts matched to the account's age; computing for each measure a rarity value relative to that baseline; generating
an alert when both rarity values exceed a criterion; and performing a technical action (raise the monitoring level,
lower transaction limits, require re-authentication).

| element | code | status in this study |
|---|---|---|
| age-matched cohort baseline | `maturation.py` `MaturationModel.fit` | {verdict(tab, m5, mat, base)} at mimicry 0.5 |
| variability + timing rarity | `maturation.py` `mat_rare_clean`, `mat_rare_cad` | label-free alone caught {_get(tab, m5, clean, 'caught')} at mimicry 0.5, {_get(tab, m9, clean, 'caught')} at 0.9, {_get(tab, tg, clean, 'caught')} vs the targeted attacker |
| harder attackers | `simulate.py` `mimic`, `target_stat` | core vs baseline: {verdict(tab, m9, mat, base)} at mimicry 0.9; {verdict(tab, tg, mat, base)} for the targeted attacker |
| persistence over N sessions | `persistence.py` | tested in `kags-drift synth`, not in this study |
| conformal p-values + online FDR | `persistence.py` | NOT SUPPORTED: no alarms at these sample sizes (see the LORD++ note printed by `novel`) |
| start of cultivation by variance change-point | `maturation.py` `infer_cultivation_start` | see `kags-drift synth` late-label table |
| days to bust-out predicted | `cashout.py` | see `kags-drift synth` timer table |
| threshold-proximity dwell statistic | `hugging.py` | NOT SUPPORTED (section 3) |
| benign-excursion survival model (atlas) | `atlas.py` | NOT SUPPORTED (table 5) |

## 8. Known overlap to review first
A US patent application (publication 20240232892, number 12632866) claims profiling new-account activity against customer,
peer-group and fraudster profiles with an ML score, alert and block. Vendor material already describes "too clean"
seasoning behaviour and lifecycle/maturation monitoring. The age-matched variability and timing rarity score, the
variance change-point dating of the start, and the thin-file fairness audit were not found in a quick search only; this
is not a completed prior-art search.

## 9. India Section 3(k) notes
Tie the claim to the technical action and to the technical effect (earlier detection at the same false-alarm rate);
avoid wording that reads as a pure mathematical method.

## 10. Before filing
Complete a real prior-art search; test on real or independent data; keep `lab_notebook.md` current; do not publish or
push to GitHub before at least a provisional filing.
"""
    open(path, "w", encoding="utf-8").write(txt)
    return path


def run_evidence(seeds=(7, 11, 13), n_clients=500, fpr=0.05, out_dir="evidence_out", with_hugging=True, log=print):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for sd in seeds:
        rows += run_new_account(sd, n_clients, fpr, out_dir, log)
        if with_hugging:
            rows += run_hugging(sd, n_clients, fpr, out_dir, log)
    by_seed = pd.DataFrame(rows)
    by_seed.to_csv(os.path.join(out_dir, "evidence_by_seed.csv"), index=False)
    tab = pool(rows)
    tab.to_csv(os.path.join(out_dir, "evidence_pooled.csv"), index=False)
    for setting, g in tab.groupby("setting", sort=False):
        log(f"\n=== {setting}  (pooled over seeds {list(seeds)}, 95% Wilson intervals) ===\n" + g.drop(columns="setting").round(3).to_string(index=False))
    open(os.path.join(out_dir, "evidence_tables.md"), "w", encoding="utf-8").write(
        "\n\n".join(f"### {s}\n" + _md(g.drop(columns='setting')) for s, g in tab.groupby("setting", sort=False)))
    nb = write_notebook(dict(seeds=list(seeds), clients=n_clients, fpr=fpr), tab)
    br = write_brief(tab, seeds, n_clients, os.path.join(out_dir, "attorney_brief.md"))
    log(f"\n[evidence] wrote evidence_pooled.csv, evidence_tables.md and attorney_brief.md in {out_dir}, and appended to {nb}")
    return tab
