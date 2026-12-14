"""Tests for DuckDB ingestion, magic-byte detection, validation traps, and SQL triangles."""

from pathlib import Path

import duckdb
import numpy as np

from claims_reserve_engine.simulator import SimulationConfig, simulate_claims_portfolio
from claims_reserve_engine.warehouse import ClaimsWarehouse, detect_file_format


def test_detect_file_format_by_signature_not_extension(tmp_path: Path):
    # Write a Parquet file but give it a misleading .dat extension
    parquet_misnamed = tmp_path / "claims.dat"
    con = duckdb.connect(":memory:")
    con.execute(f"COPY (SELECT 1 AS a) TO '{parquet_misnamed}' (FORMAT PARQUET)")
    con.close()

    assert detect_file_format(parquet_misnamed) == "parquet"

    csv_file = tmp_path / "plain.txt"
    csv_file.write_text("a,b\n1,2\n", encoding="utf-8")
    assert detect_file_format(csv_file) == "csv"


def test_validation_catches_data_integrity_traps(tmp_path: Path):
    bad_csv = tmp_path / "bad_claims.csv"
    bad_csv.write_text(
        "payment_id,claim_id,accident_year,report_year,payment_year,dev_lag,"
        "region,line_of_business,claim_status,policy_limit,deductible,tenure_years,prior_claims,payment_amount\n"
        "1,CLM-1,2022,2021,2022,0,Nairobi,Motor,settled,50000,500,3,0,-100.0\n"
        "1,,2022,2022,2021,-1,Nairobi,Motor,pending,50000,500,3,0,250.0\n",
        encoding="utf-8",
    )

    with ClaimsWarehouse() as wh:
        wh.ingest_payments(bad_csv)
        report = wh.validate_payments()

    assert not report.is_valid
    assert report.negative_payments == 1
    assert report.invalid_payment_dates == 1
    assert report.invalid_report_dates == 1
    assert report.missing_claim_ids == 1
    assert report.duplicate_payment_ids == 1


def test_duckdb_triangle_matches_simulation_observed_diagonal(tmp_path: Path):
    sim = simulate_claims_portfolio(
        SimulationConfig(seed=42, start_year=2020, n_years=5, base_claims_per_year=70)
    )
    paths = sim.write_to_dir(tmp_path)

    with ClaimsWarehouse() as wh:
        count = wh.ingest_payments(paths["payments"])
        assert count == len(sim.payments)
        assert wh.validate_payments().is_valid

        tri = wh.build_loss_triangle()
        assert tri.accident_years == [2020, 2021, 2022, 2023, 2024]
        assert tri.dev_lags == [0, 1, 2, 3, 4]

        latest = tri.latest_diagonal()
        for idx, ay in enumerate(tri.accident_years):
            # Tolerance accounts for per-payment 2-decimal rounding across rows
            assert abs(latest[idx] - sim.ground_truth_observed[ay]) < 2.0

        # Lower triangle must be NaN
        assert np.isnan(tri.cumulative[4, 1])
        assert np.isnan(tri.cumulative[3, 2])


def test_duckdb_source_ingested_read_only(tmp_path: Path):
    sim = simulate_claims_portfolio(
        SimulationConfig(seed=11, start_year=2021, n_years=3, base_claims_per_year=30)
    )
    paths = sim.write_to_dir(tmp_path)
    src_db = tmp_path / "source.duckdb"

    src_con = duckdb.connect(str(src_db))
    src_con.execute(f"CREATE TABLE claim_payments AS SELECT * FROM read_csv_auto('{paths['payments']}')")
    src_con.close()

    assert detect_file_format(src_db) == "duckdb"
    mtime_before = src_db.stat().st_mtime_ns

    with ClaimsWarehouse() as wh:
        n_rows = wh.ingest_payments(src_db)
        assert n_rows == len(sim.payments)

    assert src_db.stat().st_mtime_ns == mtime_before
