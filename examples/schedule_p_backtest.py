"""Backtest the reserving engine on real US insurer data (CAS / NAIC Schedule P).

For each insurer and line, the engine sees only payments made by the valuation
year. Its 10-year projections are then compared with what was actually paid.

    python examples/schedule_p_backtest.py schedule_p.csv --out results.csv

The data is not bundled. Get it from the CAS "Loss Reserving Data Pulled from
NAIC Schedule P" page, stacking the line files with a LOB column. The clrd2025.csv
file in the CAS `chainladder` package is already in that layout.
"""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
from collections import defaultdict
from pathlib import Path

from claims_reserve_engine.reserving import cape_cod, chain_ladder
from claims_reserve_engine.warehouse import ClaimsWarehouse

N = 10  # accident years and development lags in a complete Schedule P square


def load_squares(path: Path) -> tuple[dict, dict, int]:
    """Return complete paid squares and net premiums keyed by (line, insurer code)."""
    paid: dict = defaultdict(dict)
    premium: dict = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            key = (r["LOB"], r["GRCODE"])
            ay = int(r["AccidentYear"])
            paid[key][ay, int(r["DevelopmentLag"])] = float(r["CumPaidLoss"])
            premium[key][ay] = float(r["EarnedPremNet"])
    full = {k: v for k, v in paid.items() if len(v) == N * N}
    return full, premium, len(paid) - len(full)


def write_payments(square: dict, val_year: int, path: Path, drop_zero: bool = False) -> None:
    """Write the visible cells as incremental payment rows, the engine's input format."""
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["payment_id", "claim_id", "accident_year", "report_year",
                    "payment_year", "payment_amount"])
        for n, ((ay, lag), cum) in enumerate(sorted(square.items())):
            year = ay + lag - 1
            amount = cum - (square[ay, lag - 1] if lag > 1 else 0.0)
            if year <= val_year and not (drop_zero and amount == 0):
                w.writerow([n, f"AY{ay}", ay, ay, year, amount])


def run_engine(square: dict, premium: dict | None, val_year: int, tmp: Path) -> dict:
    """Ingest through the DuckDB warehouse and reserve; compare with actual outcomes."""
    csv_path = tmp / "payments.csv"
    write_payments(square, val_year, csv_path)
    with ClaimsWarehouse() as wh:
        wh.ingest_payments(csv_path)
        tri = wh.build_loss_triangle()
    years = tri.accident_years
    cl = chain_ladder(tri)
    actual = sum(square[ay, N] - square[ay, val_year - ay + 1] for ay in years)
    row = {"actual": actual, "chain_ladder": cl.total_reserve,
           "mack_se": cl.total_standard_error, "cape_cod": math.nan}
    if premium and all(premium[ay] > 0 for ay in years):
        try:
            row["cape_cod"] = cape_cod(tri, premium).total_reserve
        except ValueError:  # no net payments, so no positive expected loss ratio
            pass
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, default=Path("schedule_p_results.csv"))
    args = ap.parse_args()

    squares, premium, skipped = load_squares(args.data)
    print(f"{len(squares)} complete insurer-lines; {skipped} incomplete ones skipped")

    totals: dict = defaultdict(lambda: defaultdict(float))
    prem_totals: dict = defaultdict(lambda: defaultdict(float))
    for (lob, code), sq in squares.items():
        for cell, v in sq.items():
            totals[lob][cell] += v
        for ay, v in premium[lob, code].items():
            prem_totals[lob][ay] += v

    rows = []
    with tempfile.TemporaryDirectory() as d:
        jobs = [((lob, "ALL"), sq, prem_totals[lob]) for lob, sq in sorted(totals.items())]
        jobs += [(k, sq, premium[k]) for k, sq in sorted(squares.items())]
        for (lob, code), sq, prem in jobs:
            val_year = min(ay for ay, _ in sq) + N - 1
            rows.append({"lob": lob, "insurer": code, **run_engine(sq, prem, val_year, Path(d))})

    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'line':<10}{'actual':>14}{'chain ladder':>14}{'error':>8}{'Mack SE':>12}{'cape cod':>14}{'error':>8}")
    for r in (r for r in rows if r["insurer"] == "ALL"):
        a = r["actual"]
        print(f"{r['lob']:<10}{a:>14,.0f}{r['chain_ladder']:>14,.0f}{r['chain_ladder'] / a - 1:>8.1%}"
              f"{r['mack_se']:>12,.0f}{r['cape_cod']:>14,.0f}{r['cape_cod'] / a - 1:>8.1%}")
    missing = sum(math.isnan(r["cape_cod"]) for r in rows)
    print(f"Cape Cod gave no result for {missing} insurer-lines")
    print(f"Per-insurer results: {args.out}")


if __name__ == "__main__":
    main()
