"""
Alert triage for overloaded security teams: reason codes, priority, tier and a graduated action.

Reason codes are transparent HEURISTIC rules over the drift features (not model attributions).
Thresholds are illustrative defaults; tune them on your own data.
"""
from __future__ import annotations

REASONS = {
    "sustained_outward_drift": "behavior keeps moving away from the client's baseline and is not settling",
    "not_settling": "drift velocity has not decayed; a genuine life event would normally level off",
    "multi_channel_shift": "several behavior channels shifted at the same time",
    "payee_or_amount_shift": "new-payee / amount behavior moved sharply (channels attackers must touch)",
    "precursor_activity": "failed logins, reset requests or support contacts well above this client's norm",
    "baseline_creep": "the client's adaptive baseline is being pulled steadily away from the anchor",
    "high_drift_energy": "accumulated drift energy is high (low-and-slow pattern)",
}

ACTIONS = {
    "critical": "hold high-value transfers, require step-up authentication, queue for analyst review now",
    "high": "step-up authentication for new payees and limit changes; cool-down on new beneficiaries",
    "watch": "no customer friction; raise monitoring and keep on the watch list",
}


def reason_codes(k: dict) -> list[str]:
    out = []
    if k.get("Vz", 0) > 1.0 and k.get("settle_ratio", 1) > 0.5 and k.get("L_excess", 0) > 0.5:
        out.append("sustained_outward_drift")
    if k.get("settle_ratio", 0) > 0.6 and k.get("L_excess", 0) > 1.0:
        out.append("not_settling")
    if k.get("breadth", 0) >= 3:
        out.append("multi_channel_shift")
    if k.get("ez_action", 0) > 1.5:
        out.append("payee_or_amount_shift")
    if k.get("prec_ratio", 0) > 3.0:
        out.append("precursor_activity")
    if k.get("creep", 0) > 1.0 and k.get("creep_rate", 0) > 0.02:
        out.append("baseline_creep")
    if k.get("E", 0) > 15.0:
        out.append("high_drift_energy")
    return out


def tier(score: float | None, threshold: float, reasons: list[str]) -> str | None:
    if score is None:
        return None
    if score > threshold:
        serious = len(reasons) >= 3 or "precursor_activity" in reasons or score > 0.5 * (1 + threshold)
        return "critical" if serious else "high"
    return "watch" if score > 0.7 * threshold else None


def priority(score: float, k: dict) -> float:
    """Ranking key for the analyst queue: model score boosted by precursor activity and breadth."""
    boost = 1.0 + 0.25 * min(k.get("prec_ratio", 0.0), 8.0) / 8.0 + 0.05 * min(k.get("breadth", 0), 6)
    return round(float(score) * boost, 6)


def recommended_action(t: str | None) -> str | None:
    return ACTIONS.get(t) if t else None
