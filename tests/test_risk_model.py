"""Tests for regional exposure summary, BH-FDR correction, and severity model vs. baseline."""

from pathlib import Path

import pytest

from claims_reserve_engine.risk_model import (
    benjamini_hochberg,
    fit_severity_model,
    regional_exposure_summary,
    risk_factor_scan,
)
from claims_reserve_engine.simulator import SimulationConfig, simulate_claims_portfolio
from claims_reserve_engine.warehouse import ClaimsWarehouse


def test_benjamini_hochberg_exact_values_and_monotonicity():
    p_vals = [0.005, 0.04, 0.011, 0.25, 0.80]
    q_vals = benjamini_hochberg(p_vals)

    assert len(q_vals) == len(p_vals)
    # Smallest p=0.005 -> rank 1 -> 0.005 * 5 / 1 = 0.025
    assert q_vals[0] == pytest.approx(0.025, rel=1e-6)
    # Second smallest p=0.011 -> rank 2 -> 0.011 * 5 / 2 = 0.0275
    assert q_vals[2] == pytest.approx(0.0275, rel=1e-6)
    # All q_values bounded in [0, 1] and >= corresponding p_values
    for p, q in zip(p_vals, q_vals):
        assert p <= q <= 1.0


def test_risk_analytics_and_severity_model_beats_baseline(tmp_path: Path):
    sim = simulate_claims_portfolio(
        SimulationConfig(seed=42, start_year=2020, n_years=5, base_claims_per_year=200)
    )
    paths = sim.write_to_dir(tmp_path)

    with ClaimsWarehouse() as wh:
        wh.ingest_payments(paths["payments"])

        regional = regional_exposure_summary(wh.con)
        assert len(regional) == 5
        for row in regional:
            assert row.settled_claims + row.pending_claims == row.total_claims
            assert 0.0 <= row.settlement_rate <= 1.0

        factors = risk_factor_scan(wh.con)
        by_name = {f.factor: f for f in factors}
        assert "line_of_business" in by_name
        assert "region" in by_name
        assert by_name["line_of_business"].significant_fdr_05 is True
        assert by_name["prior_claims"].significant_fdr_05 is True

        sev = fit_severity_model(wh.con)
        assert sev.model_rmse_log < sev.baseline_rmse_log
        assert sev.rmse_improvement_pct > 5.0
        assert sev.r2_log > 0.10
