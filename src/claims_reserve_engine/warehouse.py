"""DuckDB-backed ingestion, data-integrity validation, and SQL loss-triangle builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np

from claims_reserve_engine.reserving import LossTriangle

FileFormat = Literal["parquet", "duckdb", "sqlite", "csv"]


def detect_file_format(path: str | Path) -> FileFormat:
    """Identify supported data formats by file signature (magic bytes) rather than extension."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    with file_path.open("rb") as fh:
        header = fh.read(16)

    if header.startswith(b"PAR1"):
        return "parquet"
    if header.startswith(b"SQLite format 3\x00"):
        return "sqlite"
    if len(header) >= 12 and header[8:12] == b"DUCK":
        return "duckdb"
    return "csv"


@dataclass
class ValidationReport:
    """Result of running SQL data-integrity checks on ingested claims payments."""

    total_rows: int
    negative_payments: int = 0
    invalid_payment_dates: int = 0
    invalid_report_dates: int = 0
    missing_claim_ids: int = 0
    duplicate_payment_ids: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.issues) == 0


class ClaimsWarehouse:
    """Out-of-core DuckDB warehouse for claim-level ingestion and SQL triangle compilation."""

    def __init__(self, db_path: str | Path = ":memory:", memory_limit: str = "2GB") -> None:
        self.db_path = str(db_path)
        self.con = duckdb.connect(self.db_path)
        self.con.execute(f"SET memory_limit = '{memory_limit}'")

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> ClaimsWarehouse:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def ingest_payments(self, path: str | Path, table_name: str = "claim_payments") -> int:
        """Ingest claim payments from CSV, Parquet, or a read-only DuckDB source."""
        file_path = Path(path).resolve()
        fmt = detect_file_format(file_path)

        if fmt == "parquet":
            self.con.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM read_parquet(?)",
                [str(file_path)],
            )
        elif fmt == "csv":
            self.con.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM read_csv_auto(?, header=true)",
                [str(file_path)],
            )
        elif fmt == "duckdb":
            self.con.execute(f"ATTACH '{file_path}' AS src_db (READ_ONLY)")
            try:
                self.con.execute(
                    f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM src_db.claim_payments"
                )
            finally:
                self.con.execute("DETACH src_db")
        else:
            raise ValueError(f"Unsupported format '{fmt}' for payments ingestion.")

        row_count = self.con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        return int(row_count)

    def ingest_exposures(self, path: str | Path, table_name: str = "earned_premiums") -> int:
        """Ingest accident-year earned premiums from CSV or Parquet."""
        file_path = Path(path).resolve()
        fmt = detect_file_format(file_path)

        if fmt == "parquet":
            self.con.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM read_parquet(?)",
                [str(file_path)],
            )
        elif fmt == "csv":
            self.con.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM read_csv_auto(?, header=true)",
                [str(file_path)],
            )
        else:
            raise ValueError(f"Unsupported format '{fmt}' for exposures ingestion.")

        row_count = self.con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        return int(row_count)

    def validate_payments(self, table_name: str = "claim_payments") -> ValidationReport:
        """Run SQL data-quality traps against ingested claim payments."""
        row = self.con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                SUM(CASE WHEN payment_amount < 0 THEN 1 ELSE 0 END) AS neg_payments,
                SUM(CASE WHEN payment_year < accident_year THEN 1 ELSE 0 END) AS bad_pay_dates,
                SUM(CASE WHEN report_year < accident_year THEN 1 ELSE 0 END) AS bad_rep_dates,
                SUM(CASE WHEN claim_id IS NULL OR TRIM(CAST(claim_id AS VARCHAR)) = '' THEN 1 ELSE 0 END) AS missing_ids,
                COUNT(*) - COUNT(DISTINCT payment_id) AS dup_payment_ids
            FROM {table_name}
            """
        ).fetchone()

        total_rows = int(row[0] or 0)
        neg_payments = int(row[1] or 0)
        bad_pay_dates = int(row[2] or 0)
        bad_rep_dates = int(row[3] or 0)
        missing_ids = int(row[4] or 0)
        dup_payment_ids = int(row[5] or 0)

        issues: list[str] = []
        if neg_payments > 0:
            issues.append(f"Found {neg_payments} negative payment_amount rows.")
        if bad_pay_dates > 0:
            issues.append(f"Found {bad_pay_dates} rows where payment_year < accident_year.")
        if bad_rep_dates > 0:
            issues.append(f"Found {bad_rep_dates} rows where report_year < accident_year.")
        if missing_ids > 0:
            issues.append(f"Found {missing_ids} rows with missing claim_id.")
        if dup_payment_ids > 0:
            issues.append(f"Found {dup_payment_ids} duplicate payment_id values.")

        return ValidationReport(
            total_rows=total_rows,
            negative_payments=neg_payments,
            invalid_payment_dates=bad_pay_dates,
            invalid_report_dates=bad_rep_dates,
            missing_claim_ids=missing_ids,
            duplicate_payment_ids=dup_payment_ids,
            issues=issues,
        )

    def build_loss_triangle(
        self,
        table_name: str = "claim_payments",
        line_of_business: str | None = None,
        region: str | None = None,
    ) -> LossTriangle:
        """Compile a cumulative loss development triangle directly in DuckDB SQL."""
        filters: list[str] = []
        params: list[str] = []
        if line_of_business is not None:
            filters.append("line_of_business = ?")
            params.append(line_of_business)
        if region is not None:
            filters.append("region = ?")
            params.append(region)

        where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""

        rows = self.con.execute(
            f"""
            WITH filtered AS (
                SELECT
                    CAST(accident_year AS INTEGER) AS accident_year,
                    CAST(payment_year - accident_year AS INTEGER) AS dev_lag,
                    CAST(payment_amount AS DOUBLE) AS payment_amount
                FROM {table_name}
                {where_clause}
            ),
            bounds AS (
                SELECT
                    MIN(accident_year) AS min_ay,
                    MAX(accident_year) AS max_ay,
                    MAX(accident_year + dev_lag) AS valuation_year
                FROM filtered
            ),
            grid AS (
                SELECT
                    ay.accident_year,
                    dl.dev_lag
                FROM generate_series((SELECT min_ay FROM bounds), (SELECT max_ay FROM bounds)) AS ay(accident_year)
                CROSS JOIN generate_series(0, (SELECT valuation_year - min_ay FROM bounds)) AS dl(dev_lag)
                WHERE ay.accident_year + dl.dev_lag <= (SELECT valuation_year FROM bounds)
            ),
            incremental AS (
                SELECT
                    g.accident_year,
                    g.dev_lag,
                    COALESCE(SUM(f.payment_amount), 0.0) AS incr_paid
                FROM grid g
                LEFT JOIN filtered f
                    ON g.accident_year = f.accident_year
                   AND g.dev_lag = f.dev_lag
                GROUP BY g.accident_year, g.dev_lag
            )
            SELECT
                accident_year,
                dev_lag,
                SUM(incr_paid) OVER (
                    PARTITION BY accident_year
                    ORDER BY dev_lag
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS cum_paid
            FROM incremental
            ORDER BY accident_year, dev_lag
            """,
            params,
        ).fetchall()

        if not rows:
            raise ValueError("No claim payment rows matched the requested triangle filters.")

        accident_years = sorted({int(r[0]) for r in rows})
        dev_lags = sorted({int(r[1]) for r in rows})
        ay_index = {ay: idx for idx, ay in enumerate(accident_years)}
        lag_index = {lag: idx for idx, lag in enumerate(dev_lags)}

        matrix = np.full((len(accident_years), len(dev_lags)), np.nan, dtype=float)
        for ay, lag, cum_paid in rows:
            matrix[ay_index[int(ay)], lag_index[int(lag)]] = float(cum_paid)

        return LossTriangle(
            accident_years=accident_years,
            dev_lags=dev_lags,
            cumulative=matrix,
        )

    def load_earned_premiums(self, table_name: str = "earned_premiums") -> dict[int, float]:
        """Return accident_year -> earned_premium mapping from DuckDB."""
        rows = self.con.execute(
            f"SELECT CAST(accident_year AS INTEGER), CAST(earned_premium AS DOUBLE) "
            f"FROM {table_name} ORDER BY accident_year"
        ).fetchall()
        return {int(ay): float(ep) for ay, ep in rows}
