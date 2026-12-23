"""
CERT Insider Threat Test Dataset (CMU SEI, DOI 10.1184/R1/12841247): file discovery, answers, stand-in generator.

The heavy lifting (clean + aggregate) lives in ``cert_lake.py`` (bronze -> silver -> gold). This module knows
where things are and what the channels mean.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

KEYS = ["user", "day"]
WANT = {
    "logon": {"date", "user", "pc", "activity"},
    "device": {"date", "user", "pc", "activity"},
    "file": {"date", "user", "pc", "filename"},
    "email": {"date", "user", "pc", "to", "cc", "bcc", "size", "attachments"},
    "http": {"date", "user", "pc", "url"},
}
STEMS = {"logon": "logon", "device": "device", "devices": "device", "file": "file", "files": "file",
         "email": "email", "http": "http"}

JOB = r"monster|careerbuilder|indeed|simplyhired|jobhunt|hotjobs|jobsearch|resume|career"
CLOUD = r"dropbox|drive\.google|mediafire|megaupload|rapidshare|4shared|zippyshare|sendspace|wetransfer|box\.com|onedrive|mega\.nz"
LEAK = r"wikileaks|pastebin|leak|anonymo"
TOOL = r"keylog|spyware|hack|crack|exploit|malware|trojan|spy"
EXE = {"exe", "bat", "msi", "com", "scr"}
ARCH = {"zip", "rar", "7z", "tar", "gz", "bz2"}
DOC = {"doc", "docx", "pdf", "xls", "xlsx", "ppt", "pptx", "txt", "csv"}

COUNT_COLS = ["logon_n", "logon_after", "logon_pcs", "usb_n", "usb_after", "file_n", "file_exe", "file_arch",
              "file_doc", "file_after", "mail_n", "mail_ext", "mail_attach", "mail_size_kb", "mail_rcpt",
              "mail_after", "http_n", "http_domains", "http_job", "http_cloud", "http_leak", "http_tool",
              "http_after"]
HOUR_COLS = ["logon_first_hr", "logoff_last_hr"]
DIMS = COUNT_COLS + HOUR_COLS

DEFAULT_DATA = os.environ.get("KAGS_CERT_DIR", r"D:\dataset")


# ------------------------------------------------------------------------------ discovery
def _kind_of(fname):
    stem, ext = os.path.splitext(fname)
    return STEMS.get(stem.lower()) if ext.lower() == ".csv" else None


def _walk(root):
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if not d.startswith("_lake")]
        yield dp, fn


def _kinds_under(base):
    found = {}
    for dp, fn in _walk(base):
        for f in fn:
            k = _kind_of(f)
            p = os.path.join(dp, f)
            if k and (k not in found or len(p) < len(found[k])):
                found[k] = p
    return found


def release_label(path, release=None):
    if release:
        m = re.search(r"(\d+\.\d+)", release)
        return f"r{m.group(1)}" if m else release
    for part in reversed(os.path.normpath(path).split(os.sep)):
        m = re.fullmatch(r"(?i)r?(\d+\.\d+)", part)
        if m:
            return f"r{m.group(1)}"
    return "default"


def pick_release(root, release=None):
    """Return (folder, {kind: path}, label). Refuses to guess when several releases sit under ``root``."""
    dirs = [dp for dp, fn in _walk(root) if any(_kind_of(f) == "logon" for f in fn)]
    if release:
        v = re.sub(r"(?i)^r", "", release.strip())
        dirs = [d for d in dirs if v in d]
    if not dirs:
        raise SystemExit(f"No logon.csv found under {root}" + (f" for release {release}" if release else "") +
                         ". Extract the CERT archive (e.g. r4.2.tar.bz2) there first.")
    if len(dirs) > 1:
        raise SystemExit("Several CERT releases found:\n  " + "\n  ".join(dirs) +
                         "\nRe-run with --release r4.2 (or r6.2, ...) to choose one.")
    return dirs[0], _kinds_under(dirs[0]), release_label(dirs[0], release)


# ------------------------------------------------------------------------------ answers
def load_answers(root, label="default", log=print):
    """Ground-truth insider windows for one release. Returns user, scenario, start, end."""
    ver = re.search(r"(\d+\.\d+)", label)
    ver = ver.group(1) if ver else None
    cands = [os.path.join(dp, f) for dp, fn in _walk(root) for f in fn if re.match(r"insiders.*\.csv$", f, re.I)]
    if cands:
        a = pd.read_csv(sorted(cands, key=len)[0])
        a.columns = [c.strip().lower() for c in a.columns]
        dcol = next((c for c in a.columns if c == "dataset"), None)
        versioned = dcol is not None and a[dcol].astype(str).str.contains(r"\d+\.\d+").any()
        if versioned and ver:
            sel = a[dcol].astype(str).str.contains(re.escape(ver), regex=True)
            if not sel.any():
                raise SystemExit(f"insiders.csv has no rows for release {ver}; its 'dataset' values are "
                                 f"{sorted(a[dcol].astype(str).unique())[:10]}")
            a = a[sel]
        elif versioned and a[dcol].astype(str).nunique() > 1:
            raise SystemExit("insiders.csv covers several releases; re-run with --release r4.2 (or similar).")
        ucol = next(c for c in a.columns if "user" in c)
        scol = next((c for c in a.columns if "start" in c), None)
        ecol = next((c for c in a.columns if c.startswith("end")), None)
        sc = next((c for c in a.columns if "scenario" in c), None)
        out = pd.DataFrame({"user": a[ucol].astype(str).str.upper().str.split("/").str[-1].str.strip(),
                            "scenario": a[sc].to_numpy() if sc else 0})
        if scol and ecol:
            out["start"] = pd.to_datetime(a[scol].to_numpy(), errors="coerce")
            out["end"] = pd.to_datetime(a[ecol].to_numpy(), errors="coerce")
            if out["start"].notna().any():
                return out.dropna(subset=["start", "end"]).reset_index(drop=True)
    rows = []                         # fallback: per-insider detail files, e.g. r4.2-1/r4.2-1-ACM2278.csv
    for dp, fn in _walk(root):
        for f in fn:
            m = re.match(r"r([\d.]+)-(\d)-([A-Za-z0-9]+)\.csv$", f)
            if not m or (ver and m.group(1) != ver):
                continue
            txt = open(os.path.join(dp, f), errors="ignore").read()
            ds = pd.to_datetime(re.findall(r"\d\d/\d\d/\d{4} \d\d:\d\d:\d\d", txt), format="%m/%d/%Y %H:%M:%S",
                                errors="coerce").dropna()
            if len(ds):
                rows.append(dict(user=m.group(3).upper(), scenario=int(m.group(2)), start=ds.min(), end=ds.max()))
    if not rows:
        raise SystemExit(f"Could not find the insider answers (insiders.csv or per-insider files) under {root}.\n"
                         "Download the 'answers' package from the same CERT page and extract it inside that folder.")
    return pd.DataFrame(rows)


def build_tables(data_dir, max_rows=None, chunk=2_000_000, min_days=45, release=None, lake=None, log=print):
    """Convenience: run bronze -> silver -> gold and return (sessions, clients, day0)."""
    from .cert_lake import ensure_gold
    s, c, meta = ensure_gold(data_dir, lake=lake, release=release, rebuild=True, max_rows=max_rows,
                             chunk=chunk, min_days=min_days, log=log)
    return s, c, pd.Timestamp(meta["day0"])


# ------------------------------------------------------------------------------ stand-in generator
def make_sample(out, n_users=120, n_days=240, insider_frac=0.1, seed=0, hard=True):
    """CERT-format STAND-IN (not real CERT). hard=True adds person-to-person differences, subtle insiders of
    varying intensity and normal-but-unusual decoys (crunch time, USB backups, holidays)."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(out, "answers"), exist_ok=True)
    start = pd.Timestamp("2010-01-04")
    users = [f"{a}{b:04d}" for a, b in zip(rng.choice(list("ABCDEFGH"), n_users) + "XY", range(1000, 1000 + n_users))]
    n_ins = max(int(insider_frac * n_users), 4)
    ins = {u: dict(scn=int(rng.integers(1, 4)), s=int(rng.integers(min(80, n_days // 3), max(n_days - 50, n_days // 3 + 1))), L=int(rng.integers(15, 30)),
                   k=float(rng.uniform(0.12, 0.8)) if hard else 1.0)
           for u in rng.choice(users, n_ins, replace=False)}
    normal = [u for u in users if u not in ins]
    decoy = {}
    if hard:
        for u in normal:
            r = rng.random()
            if r < 0.15:
                decoy[u] = ("crunch", int(rng.integers(min(60, n_days // 3), max(n_days - 40, n_days // 3 + 1))), int(rng.integers(10, 25)))
            elif r < 0.25:
                decoy[u] = ("backup", int(rng.integers(min(60, n_days // 3), max(n_days - 40, n_days // 3 + 1))), int(rng.integers(3, 8)))
    logon, device, file, email, http = [], [], [], [], []
    fmt = "%m/%d/%Y %H:%M:%S"

    def ts(day, hour):
        return (start + pd.Timedelta(days=int(day), hours=float(hour))).strftime(fmt)

    for u in users:
        pc = f"PC-{rng.integers(1000, 9999)}"
        hr0 = rng.normal(8.5, 0.7)
        mh, mm, mf = (np.exp(rng.normal(0, 0.4, 3)) if hard else (1.0, 1.0, 1.0))
        vac = (int(rng.integers(min(20, n_days // 4), max(n_days - 20, n_days // 4 + 1))), int(rng.integers(8, 14))) if hard and rng.random() < 0.2 else None
        m = ins.get(u)
        dc = decoy.get(u)
        for d in range(n_days):
            wd = (start + pd.Timedelta(days=d)).dayofweek
            if (wd >= 5 and rng.random() > 0.05) or (vac and vac[0] <= d < vac[0] + vac[1]):
                continue
            bad = bool(m and m["s"] <= d < m["s"] + m["L"])
            k = m["k"] if bad else 1.0
            crunch = bool(dc and dc[0] == "crunch" and dc[1] <= d < dc[1] + dc[2])
            backup = bool(dc and dc[0] == "backup" and dc[1] <= d < dc[1] + dc[2])
            late = (bad and rng.random() < 0.4 * k) or (crunch and rng.random() < 0.4)
            h_in = hr0 + rng.normal(0, 0.4) - (7.0 if late else 0)
            logon.append((ts(d, h_in % 24), u, pc, "Logon"))
            logon.append((ts(d, (h_in + 8.5 + rng.normal(0, 0.5) + (3 if crunch else 0)) % 24), u, pc, "Logoff"))
            if (bad and rng.random() < 0.5 * k) or (crunch and rng.random() < 0.2):
                logon.append((ts(d, 21), u, f"PC-{rng.integers(1000, 9999)}" if bad else pc, "Logon"))
            n_usb = rng.poisson(0.05) + (int(rng.integers(2, 6) * k) if bad and m["scn"] in (1, 2) else 0) \
                + (int(rng.integers(2, 5)) if backup else 0)
            for _ in range(n_usb):
                device.append((ts(d, rng.uniform(17, 23) if bad else rng.uniform(8, 18)), u, pc, "Connect"))
            n_file = rng.poisson(0.2 * mf) + (int(rng.integers(5, 15) * k) if bad and m["scn"] in (1, 2) else 0) \
                + (int(rng.integers(5, 15)) if backup else 0)
            for _ in range(n_file):
                ex = rng.choice(["doc", "pdf", "txt"], p=[.5, .3, .2]) if not (bad and rng.random() < 0.6 * k) \
                    else rng.choice(["exe", "zip", "doc"])
                file.append((ts(d, rng.uniform(9, 17)), u, pc, f"F{rng.integers(1, 99999)}.{ex}"))
            for _ in range(rng.poisson(6 * mm * (1.4 if crunch else 1.0))):
                external = rng.random() < (0.04 if not bad else (0.5 * k if m["scn"] != 3 else 0.2 * k) + 0.04)
                to = "x@gmail.com" if external else f"p{rng.integers(1, 90)}@dtaa.com"
                att = "a.doc(12)" if (bad and rng.random() < 0.5 * k) else ""
                email.append((ts(d, rng.uniform(8, 18)), u, pc, to, "", "", f"{u}@dtaa.com",
                              int(rng.integers(500, 5000) * (6 if att else 1)), att))
            for _ in range(rng.poisson(25 * mh * (1.3 if crunch else 1.0))):
                site = f"http://www.site{rng.integers(1, 400)}.com/p{rng.integers(1, 99)}"
                if bad and rng.random() < 0.3 * k:
                    site = {1: "http://wikileaks.org/x", 2: "http://www.monster.com/jobs",
                            3: "http://keylogger-download.net/a"}[m["scn"]]
                elif bad and m["scn"] == 2 and rng.random() < 0.1 * k:
                    site = "http://dropbox.com/u"
                elif hard and rng.random() < 0.004:
                    site = "http://www.monster.com/jobs"          # ordinary people sometimes browse job sites
                http.append((ts(d, rng.uniform(8, 18)), u, pc, site))
    uid = lambda p, n: [f"{{{p}{i:06d}}}" for i in range(n)]
    pd.DataFrame(logon, columns=["date", "user", "pc", "activity"]).assign(id=uid("L", len(logon)))[["id", "date", "user", "pc", "activity"]].to_csv(os.path.join(out, "logon.csv"), index=False)
    pd.DataFrame(device, columns=["date", "user", "pc", "activity"]).assign(id=uid("D", len(device)))[["id", "date", "user", "pc", "activity"]].to_csv(os.path.join(out, "device.csv"), index=False)
    pd.DataFrame(file, columns=["date", "user", "pc", "filename"]).assign(id=uid("F", len(file)), content="x")[["id", "date", "user", "pc", "filename", "content"]].to_csv(os.path.join(out, "file.csv"), index=False)
    pd.DataFrame(email, columns=["date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments"]).assign(id=uid("E", len(email)), content="x")[["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments", "content"]].to_csv(os.path.join(out, "email.csv"), index=False)
    pd.DataFrame(http, columns=["date", "user", "pc", "url"]).assign(id=uid("H", len(http)), content="x")[["id", "date", "user", "pc", "url", "content"]].to_csv(os.path.join(out, "http.csv"), index=False)
    pd.DataFrame([dict(dataset="sample", scenario=m["scn"], details=f"sample-{m['scn']}-{u}.csv", user=u,
                       start=ts(m["s"], 8), end=ts(m["s"] + m["L"], 18)) for u, m in ins.items()]
                 ).to_csv(os.path.join(out, "answers", "insiders.csv"), index=False)
    return len(users), len(ins)
