"""Tests for cert2bank module."""
import os
import tempfile

import pytest


def test_cert2bank_smoke():
    """End-to-end smoke test with synthetic CERT sample + tiny bank sims."""
    from kags_drift.cert_data import make_sample
    from kags_drift.cert2bank import run_cert2bank

    with tempfile.TemporaryDirectory() as tmp:
        # Build tiny CERT-format synthetic dataset
        cert_dir = os.path.join(tmp, "cert_sample")
        os.makedirs(cert_dir, exist_ok=True)
        make_sample(cert_dir, 50, 60, seed=7)

        out_dir = os.path.join(tmp, "out")
        run_cert2bank(
            data_dir=cert_dir,
            out_dir=out_dir,
            sims=("retail", "mule"),
            clients=100,
            seed=7,
            fpr=0.05,
            evaders=1,
            rounds=1,
            ext=False,
            nehpfi=False,
            sigma=0.25,
        )

        # Check outputs
        assert os.path.exists(os.path.join(out_dir, "transfer.csv"))
        assert os.path.exists(os.path.join(out_dir, "transfer.md"))
        assert os.path.exists(os.path.join(out_dir, "hug_retail_standard.csv"))
        assert os.path.exists(os.path.join(out_dir, "hug_mule_standard.csv"))
        assert os.path.exists(os.path.join(out_dir, "hug_report.md"))

        # Validate transfer.csv structure
        import pandas as pd
        df = pd.read_csv(os.path.join(out_dir, "transfer.csv"))
        assert "domain" in df.columns
        assert "method" in df.columns
        assert "auc" in df.columns
        methods = set(df["method"].unique())
        assert methods >= {"raw", "adapt", "own", "ewma"}  # self may not run if rounds=1 but we set rounds=1
        assert set(df["domain"].unique()) == {"sim:retail", "sim:mule"}

        # Validate hug standard eval
        std = pd.read_csv(os.path.join(out_dir, "hug_retail_standard.csv"))
        assert "detector" in std.columns
        assert "detection" in std.columns
        assert "false_alarm" in std.columns
        detectors = set(std["detector"].unique())
        # Standard DETECTORS from redteam
        expected = {"stage 1 (baseline drift)", "stage 2 (hug-aware)"}
        assert detectors >= expected


def test_cert2bank_adaptation_changes_scores():
    """Verify that adaptation actually changes the scores vs raw CERT model."""
    from kags_drift.cert_data import make_sample
    from kags_drift.cert_lake import ensure_gold
    from kags_drift.cert_run import make_domain
    from kags_drift.universal import entity_dataset, sim_dataset, agnostic_cols
    from kags_drift.cert2bank import adapt_cert_to_target, score_with_model, _pool_cert_all, _fit_on_pool

    with tempfile.TemporaryDirectory() as tmp:
        cert_dir = os.path.join(tmp, "cert_sample")
        os.makedirs(cert_dir, exist_ok=True)
        make_sample(cert_dir, 50, 60, seed=7)

        s, c, meta = ensure_gold(cert_dir)
        cert_ds = entity_dataset("cert", s, c, make_domain(meta["dims"]), False, False, 7, shrink=True)
        target_ds = sim_dataset("retail", 100, 7, False, False)
        cols = agnostic_cols(False, False)

        # Raw model
        cert_pool = _pool_cert_all(cert_ds, cols, 120_000, 7)
        m_raw = _fit_on_pool(cert_pool, cert_ds.clients, cols, 7)
        s_raw = score_with_model(target_ds, m_raw, cols)

        # Adapted model
        m_adapt = adapt_cert_to_target(cert_ds, target_ds, cols, 7, 120_000, rounds=1)
        s_adapt = score_with_model(target_ds, m_adapt, cols)

        # Scores should differ
        diff = (s_raw - s_adapt).abs().mean()
        assert diff > 1e-6, "Adaptation should change scores"


if __name__ == "__main__":
    test_cert2bank_smoke()
    test_cert2bank_adaptation_changes_scores()
    print("All tests passed")