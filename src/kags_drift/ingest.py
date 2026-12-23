"""Load real event logs from CSV into the (client_id, t[days], channels...) layout the engine expects."""
from __future__ import annotations

import pandas as pd


def load_events(path, client_col, time_col, feature_cols, time_unit="auto", signal_cols=()) -> pd.DataFrame:
    """Read a CSV and return columns client_id, t (float days since epoch), and the feature columns.

    time_unit: "days", "seconds", "datetime", or "auto" (numeric -> seconds if > 1e8 else days;
    anything non-numeric -> parsed as datetime, UTC). Rows are sorted by (client_id, t).
    """
    df = pd.read_csv(path)
    signal_cols = list(signal_cols)
    need = [client_col, time_col, *feature_cols, *signal_cols]
    absent = [c for c in need if c not in df.columns]
    if absent:
        raise ValueError(f"columns not found in {path}: {absent}")
    raw = df[time_col]
    numeric = pd.to_numeric(raw, errors="coerce")
    if time_unit == "auto":
        if numeric.notna().all():
            time_unit = "seconds" if numeric.abs().max() > 1e8 else "days"
        else:
            time_unit = "datetime"
    if time_unit == "days":
        t = numeric.astype(float)
    elif time_unit == "seconds":
        t = numeric.astype(float) / 86400.0
    elif time_unit == "datetime":
        dt = pd.to_datetime(raw, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")
        t = dt.dt.total_seconds() / 86400.0
    else:
        raise ValueError("time_unit must be auto, days, seconds or datetime")
    out = pd.DataFrame({"client_id": df[client_col].astype(str), "t": t})
    for c in [*feature_cols, *signal_cols]:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    out = out.dropna()
    return out.sort_values(["client_id", "t"]).reset_index(drop=True)
