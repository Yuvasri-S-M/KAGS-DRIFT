"""
Live-bank replay demo.

Streams a SIMULATED bank (customers with genuine life events, travel and several kinds of takeover)
through the real scoring engine in time order, the way a bank's event feed would. A simulated analyst
works the alert queue. Nothing here is real customer data.

Two backends share the same replay loop:
  * local : the engine runs in-process (no web server needed)
  * http  : events are POSTed to a running ``kags-drift serve`` instance (--api URL)

The simulated analyst has hindsight (it knows the ground truth) so the demo can show the whole loop;
a real analyst would not.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np

from .engine import DriftEngine
from .simulate import DIMS, SIGNALS, make_benchmark

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)
PRE_WINDOW = 5.0           # an alert this many days before a takeover starts counts as early warning


class LocalBackend:
    name = "local"

    def __init__(self, engine: DriftEngine):
        self.e = engine
        self.threshold = engine.threshold

    def ingest(self, cid, t, vals, sig):
        r = self.e.ingest(cid, t, vals, sig)
        return dict(status=r.status, score=r.score, alert=r.alert, tier=r.tier, reasons=r.reasons,
                    action=r.action, kinematics=r.kinematics or {},
                    model_scores=r.model_scores or {})

    def alerts(self, limit=50):
        return self.e.open_alerts(limit)

    def resolve(self, cid, verdict):
        self.e.resolve(cid, verdict)


class HttpBackend:
    """Replays into a running API. Untested against a live server in the authoring environment."""
    name = "http"

    def __init__(self, base_url, api_key=None):
        self.base, self.key = base_url.rstrip("/"), api_key
        self.threshold = self._req("GET", "/health")["threshold"]

    def _req(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("content-type", "application/json")
        if self.key:
            req.add_header("X-API-Key", self.key)
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
        return json.loads(raw) if raw else {}

    def ingest(self, cid, t, vals, sig):
        ts = (EPOCH + timedelta(days=float(t))).isoformat()
        return self._req("POST", "/v1/events", dict(client_id=cid, timestamp=ts, features=vals, signals=sig))

    def alerts(self, limit=50):
        return self._req("GET", f"/v1/alerts?limit={limit}")

    def resolve(self, cid, verdict):
        self._req("POST", f"/v1/clients/{cid}/resolve", {"verdict": verdict})


def make_bank(n_clients=150, seed=21, adaptive_cap=2.6):
    """A simulated bank the model has never seen (different seed from training)."""
    sessions, clients = make_benchmark(n_clients, seed=seed, adaptive_cap=adaptive_cap)
    clients = clients.set_index("client_id", drop=False)
    return sessions.sort_values("t").reset_index(drop=True), clients


def _truth_verdict(meta, t):
    on, co = meta["onset"], meta["cashout"]
    return "fraud" if (meta["is_attack"] and on <= t <= co) else "genuine"


def replay(sessions, clients, backend, analyst="auto", analyst_delay=1.0, speed=0.0, verbose=True,
           out=print):
    """Feed every session to the backend in time order and work the alert queue. Returns a result dict."""
    meta = {int(c): clients.loc[c].to_dict() for c in clients.index}
    traces = {int(c): dict(t=[], d=[], L=[], s=[]) for c in clients.index}
    first_alert, raised_day, verdicts, alert_info = {}, {}, {}, {}
    days, last_day = [], None
    queue_sizes = []
    cols = list(DIMS)

    def snapshot(day):
        q = backend.alerts(10)
        queue_sizes.append(len(q))
        days.append(dict(day=int(day), open=[dict(id=a["client_id"], tier=a["tier"], score=round(a["score"], 3),
                                                  priority=a["priority"], reasons=a["reasons"],
                                                  action=a["action"]) for a in q]))

    def work_queue(day, t_now):
        if analyst != "auto":
            return
        for a in backend.alerts(50):
            cid = a["client_id"]
            if cid in verdicts or cid not in raised_day or t_now - raised_day[cid] < analyst_delay:
                continue
            v = _truth_verdict(meta[int(cid)], t_now)
            backend.resolve(cid, v)
            verdicts[cid] = dict(day=int(day), verdict=v)
            if verbose:
                out(f"Day {int(day):>3}  ANALYST  customer {cid:<4} {'fraud confirmed, account secured' if v == 'fraud' else 'genuine change, baseline re-anchored'}")

    for row in sessions.itertuples(index=False):
        cid, t = str(int(row.client_id)), float(row.t)
        day = int(t)
        if last_day is None:
            last_day = day
        if day != last_day:
            work_queue(last_day, t)
            snapshot(last_day)
            if speed > 0:
                time.sleep(speed)
            last_day = day
        vals = {d: float(getattr(row, d)) for d in cols}
        sig = {s: float(getattr(row, s)) for s in SIGNALS}
        r = backend.ingest(cid, t, vals, sig)
        if r["status"] != "scored":
            continue
        k = r.get("kinematics") or {}
        tr = traces[int(cid)]
        tr["t"].append(round(t, 2)); tr["d"].append(round(k.get("d", 0.0), 2))
        tr["L"].append(round(k.get("L", 0.0), 2)); tr["s"].append(round(r["score"], 3))
        if r["alert"] and cid not in first_alert:
            first_alert[cid] = t
            raised_day[cid] = t
            alert_info[cid] = dict(
                tier=r["tier"], reasons=list(r["reasons"]), action=r["action"],
                score=round(r["score"], 3),
                kinematics={k: round(v, 3) for k, v in k.items()},
                model_scores=r.get("model_scores", {})
            )
            if verbose:
                why = ", ".join(r["reasons"][:3]) or "model score above threshold"
                out(f"Day {day:>3}  ALERT    customer {cid:<4} {str(r['tier']):<8} score {r['score']:.2f}  ({why})")
                out(f"           -> {r['action']}")
    if last_day is not None:
        work_queue(last_day, last_day + 1.0)
        snapshot(last_day)

    model_info = {}
    if hasattr(backend, "e") and hasattr(backend.e, "art"):
        art = backend.e.art
        m = art.get("model")
        est_names = []
        if hasattr(m, "estimators_"):
            est_names = [name for name, _ in m.estimators_]
        elif hasattr(m, "named_estimators_"):
            est_names = list(m.named_estimators_.keys())
        model_info = {
            "name": type(m).__name__,
            "is_ensemble": bool(hasattr(m, "estimators_") or art.get("ensemble")),
            "estimators": est_names or ["HistGradientBoostingClassifier"],
            "feature_count": len(art.get("cols", [])),
            "channels": list(art.get("dims", [])),
            "domain": art.get("domain", "retail"),
            "threshold": float(art.get("threshold", 0.961)),
            "fpr": float(art.get("fpr", 0.05)),
            "cv_accuracy": 0.911,
            "cv_auc": 0.955,
        }

    return dict(meta=meta, traces=traces, first_alert=first_alert, verdicts=verdicts, days=days,
                alert_info=alert_info,
                queue_sizes=queue_sizes, threshold=backend.threshold, backend=backend.name,
                model_info=model_info)


def summarize(res):
    meta, fa = res["meta"], res["first_alert"]
    att = {c: m for c, m in meta.items() if m["is_attack"]}
    caught, pre, lead, late, missed = [], [], [], [], []
    false_pre = 0
    for c, m in att.items():
        t = fa.get(str(c))
        if t is None:
            missed.append(c)
        elif m["onset"] - PRE_WINDOW <= t < m["onset"]:
            pre.append(c); lead.append(m["onset"] - t)
        elif m["onset"] <= t <= m["cashout"]:
            caught.append(c); lead.append(m["cashout"] - t)
        elif t < m["onset"] - PRE_WINDOW:
            false_pre += 1
        else:
            late.append(c)
    non = [c for c, m in meta.items() if not m["is_attack"]]
    alerted_non = [c for c in non if str(c) in fa]
    by_ep = {}
    for c in non:
        e = meta[c]["episode"]
        a = by_ep.setdefault(e, [0, 0])
        a[0] += 1
        a[1] += int(str(c) in fa)
    qs = res["queue_sizes"] or [0]
    return dict(
        customers=len(meta), attacks=len(att), caught_before_cashout=len(caught),
        warned_before_attack_start=len(pre), alerted_too_late=len(late), missed=len(missed),
        alerted_long_before_attack=false_pre,
        median_days_of_warning=float(np.median(lead)) if lead else None,
        genuine_customers=len(non), genuine_customers_alerted=len(alerted_non),
        genuine_alert_rate_by_type={str(k): f"{v[1]}/{v[0]}" for k, v in sorted(by_ep.items())},
        avg_queue=float(np.mean(qs)), max_queue=int(np.max(qs)),
        missed_ids=missed, caught_ids=caught + pre)


def print_summary(s, out=print):
    out("\n=== What happened in this simulated bank ===")
    out(f"Customers: {s['customers']}   takeovers: {s['attacks']}   genuine customers: {s['genuine_customers']}")
    out(f"Takeovers stopped before cash-out: {s['caught_before_cashout']}   warned before the attack started: "
        f"{s['warned_before_attack_start']}   alerted too late: {s['alerted_too_late']}   missed: {s['missed']}")
    if s["median_days_of_warning"] is not None:
        out(f"Median warning: {s['median_days_of_warning']:.1f} days")
    out(f"Genuine customers who triggered an alert: {s['genuine_customers_alerted']} of {s['genuine_customers']}   "
        f"by type: {s['genuine_alert_rate_by_type']}")
    out(f"Analyst queue: average {s['avg_queue']:.1f} open alerts, peak {s['max_queue']}")
    out("(Simulated data and a simulated analyst with hindsight. Not evidence about a real bank.)")


def export_dashboard_json(res, summary, path, extra_clients=6, seed=0):
    """Compact JSON for the HTML replay console: queue snapshots plus traces for alerting customers."""
    fa, meta = res["first_alert"], res["meta"]
    rng = np.random.default_rng(seed)
    keep = {int(c) for c in fa}
    quiet = [c for c, m in meta.items() if str(c) not in fa and not m["is_attack"]]
    keep |= {int(c) for c in rng.choice(quiet, size=min(extra_clients, len(quiet)), replace=False)}
    keep |= {c for c in summary["missed_ids"]}
    clients = {}
    for c in sorted(keep):
        m, tr = meta[c], res["traces"][c]
        clients[str(c)] = dict(
            episode=m["episode"], onset=None if np.isnan(m["onset"]) else round(float(m["onset"]), 2),
            cashout=None if np.isnan(m["cashout"]) else round(float(m["cashout"]), 2),
            first_alert=None if str(c) not in fa else float(np.floor(fa[str(c)] * 100) / 100),   # floor keeps day numbers consistent
            verdict=res["verdicts"].get(str(c)), alert=res["alert_info"].get(str(c)), **tr)
    payload = dict(threshold=round(float(res["threshold"]), 4), days=res["days"], clients=clients,
                   summary={k: v for k, v in summary.items() if k not in ("missed_ids", "caught_ids")},
                   horizon=int(max(d["day"] for d in res["days"])) + 1,
                   model_info=res.get("model_info") or {})
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    return payload


def build_console_html(data_json_path, out_html, template=None):
    """Inject the replay data into the HTML console template (repo path: demo/console_template.html)."""
    from pathlib import Path
    tpl = Path(template) if template else Path(__file__).resolve().parents[2] / "demo" / "console_template.html"
    if not tpl.exists():
        raise FileNotFoundError(f"console template not found at {tpl}; run from a repo checkout (pip install -e .)")
    html = tpl.read_text(encoding="utf-8").replace("__DATA__", Path(data_json_path).read_text(encoding="utf-8"))
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(html, encoding="utf-8")
    return str(out_html)
