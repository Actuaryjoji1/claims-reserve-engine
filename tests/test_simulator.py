"""Tests for the seeded claim-level P&C simulator."""

from pathlib import Path

import pytest

from claims_reserve_engine.simulator import SimulationConfig, simulate_claims_portfolio


def test_simulation_is_deterministic_for_same_seed():
    cfg = SimulationConfig(seed=123, start_year=2020, n_years=5, base_claims_per_year=80)
    run_a = simulate_claims_portfolio(cfg)
    run_b = simulate_claims_portfolio(cfg)

    assert run_a.ground_truth_ultimates == run_b.ground_truth_ultimates
    assert run_a.ground_truth_reserves == run_b.ground_truth_reserves
    assert len(run_a.payments) == len(run_b.payments)
    assert run_a.payments[0] == run_b.payments[0]


def test_simulation_accounting_identity_and_valuation_cutoff():
    cfg = SimulationConfig(seed=7, start_year=2021, n_years=4, base_claims_per_year=60)
    sim = simulate_claims_portfolio(cfg)

    assert sim.valuation_year == 2024
    assert all(p["payment_year"] <= sim.valuation_year for p in sim.payments)
    assert all(p["payment_year"] >= p["accident_year"] for p in sim.payments)
    assert all(p["report_year"] >= p["accident_year"] for p in sim.payments)

    for ay in range(2021, 2025):
        diff = abs(
            (sim.ground_truth_observed[ay] + sim.ground_truth_reserves[ay])
            - sim.ground_truth_ultimates[ay]
        )
        assert diff <= 0.05


def test_simulation_writes_expected_files(tmp_path: Path):
    cfg = SimulationConfig(seed=99, start_year=2022, n_years=3, base_claims_per_year=40)
    sim = simulate_claims_portfolio(cfg)
    paths = sim.write_to_dir(tmp_path)

    assert paths["payments"].exists()
    assert paths["exposures"].exists()
    assert paths["ground_truth"].exists()


def test_simulation_rejects_too_few_years():
    with pytest.raises(ValueError, match="at least 2"):
        simulate_claims_portfolio(SimulationConfig(n_years=1))
