"""
Medallion pipeline for the CERT insider-threat dataset.

  bronze : the raw CSVs exactly as downloaded (never modified). We only inventory them: where, how big, which
           columns, which are missing.  -> <lake>/bronze/manifest.json
  silver : cleaned, typed, slim EVENT tables (one row per log event) with derived flags. Every dropped or
           repaired row is counted by reason.   -> <lake>/silver/<source>/part-*.csv.gz, cleaning_report.json
  gold   : one row per person per active day, ready for feature extraction (log-scaled channels), the people
           table with insider labels and malicious windows, and data-quality checks.
           -> <lake>/gold/sessions, clients.csv, user_day_raw, schema.json, quality.json

Each stage can be re-run on its own. Storage is CSV.gz by default (always available); ``fmt="parquet"`` uses
parquet when pyarrow is installed.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import warnings

import numpy as np
import pandas as pd

from .cert_data import (ARCH, CLOUD, COUNT_COLS, DIMS, DOC, EXE, JOB, KEYS, LEAK, TOOL, WANT, load_answers,
                        pick_release, release_label)

PIPELINE_VERSION = "3"
DEFAULT_RANGE = (pd.Timestamp("2000-01-01"), pd.Timestamp("2035-12-31"))
EXPECTED = {"logon": {"logon", "logoff"}, "device": {"connect", "disconnect"}}


# ------------------------------------------------------------------------------ storage helpers
def save_table(df, base, fmt="csv"):
    os.makedirs(os.path.dirname(base), exist_ok=True)
    if fmt == "parquet":
        df.to_parquet(base + ".parquet", index=False)
        return base + ".parquet"
    df.to_csv(base + ".csv.gz", index=False)
    return base + ".csv.gz"


def load_table(base, parse_dates=()):
    if os.path.exists(base + ".parquet"):
        return pd.read_parquet(base + ".parquet")
    if os.path.exists(base + ".csv.gz"):
        return pd.read_csv(base + ".csv.gz", parse_dates=list(parse_dates))
    raise FileNotFoundError(base)


def table_exists(base):
    return os.path.exists(base + ".parquet") or os.path.exists(base + ".csv.gz")


def default_lake(data_dir, label):
    return os.path.join(data_dir, "_lake", label)


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


# ------------------------------------------------------------------------------ bronze
def bronze(data_dir, lake=None, release=None, log=print):
    base, kinds, label = pick_release(data_dir, release)
    lake = lake or default_lake(data_dir, label)
    man = dict(created=_dt.datetime.now().isoformat(timespec="seconds"), data_dir=data_dir, release=label,
               release_dir=base, lake=lake, files={})
    for kind, path in kinds.items():
        cols = list(pd.read_csv(path, nrows=0).columns)
        have = {c.strip().lower() for c in cols}
        man["files"][kind] = dict(path=path, bytes=os.path.getsize(path), columns=cols,
                                  missing=sorted(WANT[kind] - have))
    missing_src = [k for k in WANT if k not in man["files"]]
    man["missing_sources"] = missing_src
    for kind, info in man["files"].items():
        if info["missing"]:
            log(f"[!] bronze: {kind}.csv lacks columns {info['missing']}")
    _write_json(os.path.join(lake, "bronze", "manifest.json"), man)
    log(f"[bronze] release {label} in {base}")
    for kind, info in man["files"].items():
        log(f"         {kind:7s} {info['bytes'] / 1e6:10.1f} MB  columns: {', '.join(info['columns'])}")
    if missing_src:
        log(f"[!] bronze: sources not found (their channels will be zero): {missing_src}")
    return man, lake


# ------------------------------------------------------------------------------ silver
def _parse_dates(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.to_datetime(s, format="%m/%d/%Y %H:%M:%S", errors="coerce")
        miss = d.isna()
        if miss.any():
            d = d.copy()
            d.loc[miss] = pd.to_datetime(s[miss], errors="coerce")
    return d


def clean_events(kind, raw, lo=DEFAULT_RANGE[0], hi=DEFAULT_RANGE[1]):
    """One chunk of raw rows -> (slim event frame, counters). Removal reasons are applied in order, so the
    counters partition the dropped rows."""
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    c = dict(rows_in=len(df))
    if "id" in df.columns:
        n0 = len(df)
        df = df.drop_duplicates(subset="id")
        c["duplicate_id"] = n0 - len(df)
    else:
        c["duplicate_id"] = 0
    dt = _parse_dates(df["date"])
    ok = dt.notna()
    c["bad_date"] = int((~ok).sum())
    ru = df["user"].fillna("").astype(str)
    user = ru.str.strip().str.upper().str.replace("\\", "/", regex=False).str.split("/").str[-1].str.strip()
    c["user_normalized"] = int(((user != ru) & ok & (ru != "")).sum())
    blank = user.isin(["", "NAN", "NONE", "NULL"])
    c["blank_user"] = int((ok & blank).sum())
    ok &= ~blank
    oor = ok & ((dt < lo) | (dt > hi))
    c["date_out_of_range"] = int(oor.sum())
    ok &= ~oor
    c["unknown_activity"] = 0
    if kind in EXPECTED:
        act = df["activity"].astype(str).str.strip().str.lower()
        good = act.isin(EXPECTED[kind])
        c["unknown_activity"] = int((ok & ~good).sum())
        ok &= good
    df, dt, user = df[ok], dt[ok], user[ok]
    c["rows_kept"] = int(len(df))
    h = dt.dt.hour
    ev = pd.DataFrame({"user": user.to_numpy(), "ts": dt.to_numpy(), "day": dt.dt.normalize().to_numpy(),
                       "hour": h.to_numpy().astype(np.int8),
                       "after": ((h < 7) | (h >= 19) | (dt.dt.dayofweek >= 5)).to_numpy().astype(np.int8)})
    if kind == "logon":
        a = df["activity"].astype(str).str.strip().str.lower().to_numpy()
        on, off = (a == "logon"), (a == "logoff")
        ev["pc"] = df["pc"].astype(str).to_numpy()
        ev["on"], ev["off"] = on.astype(np.int8), off.astype(np.int8)
        ev["hr_on"] = np.where(on, ev["hour"], np.nan)
        ev["hr_off"] = np.where(off, ev["hour"], np.nan)
    elif kind == "device":
        ev["connect"] = (df["activity"].astype(str).str.strip().str.lower() == "connect").to_numpy().astype(np.int8)
    elif kind == "file":
        ext = df["filename"].fillna("").astype(str).str.extract(r"\.([A-Za-z0-9]+)\s*$")[0].str.lower().fillna("")
        ev["exe"], ev["arch"], ev["doc"] = (ext.isin(s).to_numpy().astype(np.int8) for s in (EXE, ARCH, DOC))
    elif kind == "email":
        rc = df["to"].fillna("") + ";" + df["cc"].fillna("") + ";" + df["bcc"].fillna("")
        size = pd.to_numeric(df["size"], errors="coerce")
        c["bad_size"] = int(size.isna().sum())
        ev["ext"] = rc.str.contains(r"@(?!dtaa\.com)", regex=True).to_numpy().astype(np.int8)
        ev["rcpt"] = rc.str.count("@").to_numpy().astype(np.int16)
        ev["att"] = df["attachments"].fillna("").astype(str).str.len().gt(0).to_numpy().astype(np.int8)
        ev["size_kb"] = (size.fillna(0.0) / 1024.0).to_numpy().astype(np.float32)
    elif kind == "http":
        url = df["url"].fillna("").astype(str).str.lower()
        dom = url.str.extract(r"^(?:https?://)?([^/\s]+)")[0].fillna("")
        ev["dh"] = pd.util.hash_array(dom.to_numpy(dtype=object)).astype(np.int64)
        for name, pat in (("job", JOB), ("cloud", CLOUD), ("leak", LEAK), ("tool", TOOL)):
            ev[name] = url.str.contains(pat, regex=True).to_numpy().astype(np.int8)
    return ev, c


def silver(data_dir, lake=None, release=None, chunk=2_000_000, max_rows=None, date_range=None, fmt="csv",
           log=print):
    man, lake = bronze(data_dir, lake, release, log=lambda *_: None)
    lo, hi = date_range or DEFAULT_RANGE
    report = {}
    sdir = os.path.join(lake, "silver")
    for kind, info in man["files"].items():
        out = os.path.join(sdir, kind)
        shutil.rmtree(out, ignore_errors=True)
        tot, part = {}, 0
        want = WANT[kind] | {"id"}
        for raw in pd.read_csv(info["path"], usecols=lambda c: c.strip().lower() in want, chunksize=chunk,
                               nrows=max_rows, dtype=str, on_bad_lines="skip"):
            ev, c = clean_events(kind, raw, lo, hi)
            for k, v in c.items():
                tot[k] = tot.get(k, 0) + v
            if len(ev):
                save_table(ev, os.path.join(out, f"part-{part:05d}"), fmt)
                part += 1
        tot["partitions"] = part
        report[kind] = tot
        drop = tot["rows_in"] - tot["rows_kept"]
        log(f"[silver] {kind:7s} {tot['rows_in']:>12,} rows in -> {tot['rows_kept']:>12,} kept, {drop:,} dropped "
            f"(dup {tot['duplicate_id']:,}, bad date {tot['bad_date']:,}, blank user {tot['blank_user']:,}, "
            f"out of range {tot['date_out_of_range']:,}, unknown activity {tot['unknown_activity']:,}); "
            f"{tot['user_normalized']:,} user names normalized")
    report["_params"] = dict(date_min=str(lo), date_max=str(hi), max_rows=max_rows, chunk=chunk, format=fmt)
    _write_json(os.path.join(sdir, "cleaning_report.json"), report)
    return report, lake


# ------------------------------------------------------------------------------ gold
def _silver_parts(lake, kind):
    d = os.path.join(lake, "silver", kind)
    if not os.path.isdir(d):
        return []
    names = sorted({os.path.splitext(os.path.splitext(f)[0])[0] for f in os.listdir(d)})
    return [os.path.join(d, n) for n in names]


def _combine(parts, how):
    return pd.concat(parts).groupby(level=[0, 1]).agg(how) if parts else pd.DataFrame()


def _agg(kind, lake):
    parts, uniq = [], []
    for base in _silver_parts(lake, kind):
        ev = load_table(base, parse_dates=("ts", "day"))
        g = ev.groupby(KEYS)
        if kind == "logon":
            ev = ev.assign(on_after=ev["on"] * ev["after"])
            g = ev.groupby(KEYS)
            parts.append(g.agg(logon_n=("on", "sum"), logon_after=("on_after", "sum"),
                               logon_first_hr=("hr_on", "min"), logoff_last_hr=("hr_off", "max")))
            uniq.append(ev[["user", "day", "pc"]].drop_duplicates())
        elif kind == "device":
            ev = ev.assign(c_after=ev["connect"] * ev["after"])
            parts.append(ev.groupby(KEYS).agg(usb_n=("connect", "sum"), usb_after=("c_after", "sum")))
        elif kind == "file":
            ev = ev.assign(one=1)
            parts.append(ev.groupby(KEYS).agg(file_n=("one", "sum"), file_exe=("exe", "sum"), file_arch=("arch", "sum"),
                                              file_doc=("doc", "sum"), file_after=("after", "sum")))
        elif kind == "email":
            ev = ev.assign(one=1)
            parts.append(ev.groupby(KEYS).agg(mail_n=("one", "sum"), mail_ext=("ext", "sum"), mail_attach=("att", "sum"),
                                              mail_size_kb=("size_kb", "sum"), mail_rcpt=("rcpt", "sum"),
                                              mail_after=("after", "sum")))
        elif kind == "http":
            ev = ev.assign(one=1)
            parts.append(ev.groupby(KEYS).agg(http_n=("one", "sum"), http_job=("job", "sum"), http_cloud=("cloud", "sum"),
                                              http_leak=("leak", "sum"), http_tool=("tool", "sum"),
                                              http_after=("after", "sum")))
            uniq.append(ev[["user", "day", "dh"]].drop_duplicates())
    if not parts:
        return pd.DataFrame()
    if kind == "logon":
        out = _combine(parts, {"logon_n": "sum", "logon_after": "sum", "logon_first_hr": "min", "logoff_last_hr": "max"})
        out["logon_pcs"] = pd.concat(uniq).drop_duplicates().groupby(KEYS).size()
    elif kind == "http":
        out = _combine(parts, "sum")
        out["http_domains"] = pd.concat(uniq).drop_duplicates().groupby(KEYS).size()
    else:
        out = _combine(parts, "sum")
    return out


def gold(data_dir, lake=None, release=None, min_days=45, warmup_days=30.0, fmt="csv", log=print):
    man, lake = bronze(data_dir, lake, release, log=lambda *_: None)
    if not os.path.exists(os.path.join(lake, "silver", "cleaning_report.json")):
        raise SystemExit("Silver tables not found - run the silver stage first.")
    tabs = {k: _agg(k, lake) for k in WANT}
    tabs = {k: v for k, v in tabs.items() if len(v)}
    if "logon" not in tabs:
        raise SystemExit("No usable logon events survived cleaning.")
    wide = pd.concat(list(tabs.values()), axis=1).sort_index()
    for c in COUNT_COLS:
        if c not in wide:
            wide[c] = 0.0
    wide[COUNT_COLS] = wide[COUNT_COLS].fillna(0.0)
    for c, fallback in (("logon_first_hr", 9.0), ("logoff_last_hr", 17.0)):   # days with no logon event: use the
        med = wide.groupby("user")[c].transform("median")                    # PERSON'S own typical hour, not a
        wide[c] = wide[c].fillna(med).fillna(wide[c].median()).fillna(fallback)   # constant that fakes drift
    wide = wide.reset_index()
    day0 = wide["day"].min()
    wide["t"] = (wide["day"] - day0).dt.days.astype(float)
    ndays = wide.groupby("user")["t"].nunique()
    keep = ndays[ndays >= min_days].index
    dropped_users = int(wide["user"].nunique() - len(keep))
    wide = wide[wide["user"].isin(keep)].copy()
    users = sorted(keep)
    cid = {u: i for i, u in enumerate(users)}
    wide["client_id"] = wide["user"].map(cid)
    raw = wide[["client_id", "user", "day", "t"] + DIMS].sort_values(["client_id", "t"]).reset_index(drop=True)
    sessions = raw[["client_id", "t"] + DIMS].copy()
    for c in COUNT_COLS:
        sessions[c] = np.log1p(sessions[c].clip(lower=0))

    ans = load_answers(data_dir, man["release"])
    ans["onset"] = (ans["start"].dt.normalize() - day0).dt.days.astype(float)
    ans["cashout"] = (ans["end"].dt.normalize() - day0).dt.days.astype(float)
    in_logs = ans["user"].isin(keep)
    unmatched = sorted(ans.loc[~in_logs, "user"].unique())
    ans = ans[in_logs]
    clients = pd.DataFrame({"client_id": range(len(users)), "user": users})
    clients["episode"], clients["is_attack"] = "benign", False
    clients["onset"], clients["cashout"], clients["scenario"] = np.nan, np.nan, 0
    for _, r in ans.iterrows():
        i = cid[r["user"]]
        clients.loc[i, ["episode", "is_attack", "onset", "cashout", "scenario"]] = [
            f"insider_s{int(r['scenario'])}", True, r["onset"], r["cashout"], int(r["scenario"])]
    clients["is_attack"] = clients["is_attack"].astype(bool)

    first = raw.groupby("client_id")["t"].min()
    ins = clients[clients.is_attack].set_index("client_id")
    monitored = int((ins["cashout"] >= first.reindex(ins.index) + warmup_days).sum())
    quality = dict(
        users=len(users), user_days=len(raw), date_min=str(day0.date()), date_max=str(raw["day"].max().date()),
        users_dropped_too_few_days=dropped_users, nan_cells=int(sessions.isna().sum().sum()),
        inf_cells=int(np.isinf(sessions.to_numpy(dtype=float)).sum()),
        time_sorted=bool(raw.groupby("client_id")["t"].apply(lambda s: s.is_monotonic_increasing).all()),
        insiders_in_answers=int(len(ans) + len(unmatched)), insiders_matched=int(len(ans)),
        insiders_unmatched_users=unmatched[:10],
        bad_windows=int((ins["cashout"] < ins["onset"]).sum()),
        windows_outside_observed_range=int(((ins["onset"] < 0) | (ins["cashout"] > raw["t"].max())).sum()),
        insiders_with_monitored_window=monitored, warmup_days=warmup_days,
        missing_sources=man["missing_sources"],
        silver=json.load(open(os.path.join(lake, "silver", "cleaning_report.json"))))
    gdir = os.path.join(lake, "gold")
    save_table(sessions, os.path.join(gdir, "sessions"), fmt)
    save_table(raw, os.path.join(gdir, "user_day_raw"), fmt)
    clients.to_csv(os.path.join(gdir, "clients.csv"), index=False)
    meta = dict(pipeline_version=PIPELINE_VERSION, release=man["release"], day0=str(day0.date()), dims=DIMS,
                min_days=min_days, warmup_days=warmup_days, format=fmt,
                created=_dt.datetime.now().isoformat(timespec="seconds"))
    _write_json(os.path.join(gdir, "schema.json"), meta)
    _write_json(os.path.join(gdir, "quality.json"), quality)
    log(f"[gold]   {len(users)} people, {len(raw):,} person-days, {len(DIMS)} channels, "
        f"{int(clients.is_attack.sum())} insiders labeled ({monitored} have monitored days inside their window)")
    issues = []
    if quality["nan_cells"] or quality["inf_cells"]:
        issues.append("NaN/inf cells in gold sessions")
    if unmatched:
        issues.append(f"{len(unmatched)} answers users not in the logs (e.g. {unmatched[:3]})")
    if quality["bad_windows"] or quality["windows_outside_observed_range"]:
        issues.append("insider windows that are inverted or outside the observed dates")
    if monitored < clients.is_attack.sum():
        issues.append(f"{int(clients.is_attack.sum()) - monitored} insiders finish before their {warmup_days:.0f}-day warm-up ends")
    log("[gold]   checks: " + ("all clean" if not issues else "; ".join(issues)))
    return sessions, clients, meta, lake


# ------------------------------------------------------------------------------ orchestration
def gold_ready(lake):
    g = os.path.join(lake, "gold")
    return table_exists(os.path.join(g, "sessions")) and os.path.exists(os.path.join(g, "clients.csv"))


def load_gold(lake):
    g = os.path.join(lake, "gold")
    sessions = load_table(os.path.join(g, "sessions"))
    clients = pd.read_csv(os.path.join(g, "clients.csv"))
    clients["is_attack"] = clients["is_attack"].astype(bool)
    meta = json.load(open(os.path.join(g, "schema.json")))
    return sessions, clients, meta


def ensure_gold(data_dir, lake=None, release=None, rebuild=False, stage="all", max_rows=None, chunk=2_000_000,
                min_days=45, date_range=None, fmt="csv", log=print):
    """Return (sessions, clients, meta) from the gold layer, building any missing stage first."""
    if lake is None:
        _, _, label = pick_release(data_dir, release)
        lake = default_lake(data_dir, label)
    if stage == "bronze":
        bronze(data_dir, lake, release, log)
        return None, None, None
    if not rebuild and stage == "all" and gold_ready(lake):
        s_, c_, meta_ = load_gold(lake)
        if str(meta_.get("pipeline_version")) == PIPELINE_VERSION:
            log(f"[+] using existing gold tables in {lake} (add --force to rebuild)")
            return s_, c_, meta_
        log(f"[+] gold tables were built by pipeline v{meta_.get('pipeline_version')} (now v{PIPELINE_VERSION}); "
            "rebuilding gold from the existing silver tables")
        stage = "gold"
    have_silver = os.path.exists(os.path.join(lake, "silver", "cleaning_report.json"))
    if stage == "silver" or (stage == "all" and rebuild) or not have_silver:
        bronze(data_dir, lake, release, log)
        silver(data_dir, lake, release, chunk, max_rows, date_range, fmt, log)
    if stage == "silver":
        return None, None, None
    s, c, meta, _ = gold(data_dir, lake, release, min_days, fmt=fmt, log=log)
    return s, c, meta
