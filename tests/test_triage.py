from kags_drift import triage


def test_reason_codes_fire_on_expected_patterns():
    k = dict(Vz=2.0, settle_ratio=0.9, L_excess=2.0, breadth=4, ez_action=2.0, prec_ratio=5.0,
             creep=1.5, creep_rate=0.05, E=30.0)
    r = triage.reason_codes(k)
    assert {"sustained_outward_drift", "not_settling", "multi_channel_shift", "payee_or_amount_shift",
            "precursor_activity", "baseline_creep", "high_drift_energy"} <= set(r)
    assert triage.reason_codes(dict(Vz=0.0, settle_ratio=0.1, L_excess=0.0, breadth=0)) == []


def test_tiers_and_actions():
    assert triage.tier(None, 0.8, []) is None
    assert triage.tier(0.5, 0.8, []) is None
    assert triage.tier(0.6, 0.8, []) == "watch"
    assert triage.tier(0.85, 0.8, []) == "high"
    assert triage.tier(0.85, 0.8, ["precursor_activity"]) == "critical"
    assert "step-up" in triage.recommended_action("high")
    assert triage.recommended_action(None) is None


def test_priority_is_boosted_by_precursors_and_breadth():
    base = triage.priority(0.9, dict(prec_ratio=0.0, breadth=0))
    assert triage.priority(0.9, dict(prec_ratio=8.0, breadth=4)) > base
