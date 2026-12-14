"""Reproducible CLI for claims simulation, DuckDB triangles, reserving, and risk analytics."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from claims_reserve_engine.reserving import (
    bornhuetter_ferguson,
    cape_cod,
    chain_ladder,
    evaluate_against_ground_truth,
)
from claims_reserve_engine.risk_model import (
    fit_severity_model,
    regional_exposure_summary,
    risk_factor_scan,
)
from claims_reserve_engine.simulator import SimulationConfig, simulate_claims_portfolio
from claims_reserve_engine.warehouse import ClaimsWarehouse


def _cmd_simulate(args: argparse.Namespace) -> int:
    cfg = SimulationConfig(
        seed=args.seed,
        start_year=args.start_year,
        n_years=args.n_years,
        base_claims_per_year=args.base_claims,
        target_loss_ratio=args.loss_ratio,
    )
    sim = simulate_claims_portfolio(cfg)
    paths = sim.write_to_dir(args.output_dir)
    print(f"Simulated {len(sim.payments)} observed payment rows (valuation year {sim.valuation_year}).")
    for label, p in paths.items():
        print(f"  {label}: {p}")
    return 0


def _cmd_triangle(args: argparse.Namespace) -> int:
    with ClaimsWarehouse() as wh:
        wh.ingest_payments(args.payments)
        report = wh.validate_payments()
        if not report.is_valid:
            print("Data validation warnings:")
            for issue in report.issues:
                print(f"  - {issue}")
        tri = wh.build_loss_triangle(line_of_business=args.lob, region=args.region)
        print(tri.format_markdown())
    return 0


def _cmd_reserve(args: argparse.Namespace) -> int:
    with ClaimsWarehouse() as wh:
        wh.ingest_payments(args.payments)
        tri = wh.build_loss_triangle(line_of_business=args.lob, region=args.region)

        cl = chain_ladder(tri)
        results = [cl]

        if args.exposures:
            wh.ingest_exposures(args.exposures)
            eps = wh.load_earned_premiums()
            bf = bornhuetter_ferguson(tri, eps, expected_loss_ratio=args.elr)
            cc = cape_cod(tri, eps)
            results.extend([bf, cc])

    truth_reserves: dict[int, float] | None = None
    if args.ground_truth:
        payload = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
        truth_reserves = {int(k): float(v) for k, v in payload["ground_truth_reserves"].items()}

    summary: dict[str, object] = {"methods": []}
    for res in results:
        entry = {
            "method": res.method,
            "total_latest_paid": round(res.total_latest_paid, 2),
            "total_ultimate": round(res.total_ultimate, 2),
            "total_reserve": round(res.total_reserve, 2),
            "total_standard_error": res.total_standard_error,
            "expected_loss_ratio": res.expected_loss_ratio,
            "reserves_by_year": res.reserves,
        }
        if truth_reserves is not None:
            entry["ground_truth_eval"] = evaluate_against_ground_truth(res, truth_reserves)
        summary["methods"].append(entry)  # type: ignore[union-attr]

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


def _cmd_risk_report(args: argparse.Namespace) -> int:
    with ClaimsWarehouse() as wh:
        wh.ingest_payments(args.payments)
        regional = regional_exposure_summary(wh.con)
        factors = risk_factor_scan(wh.con)
        sev_model = fit_severity_model(wh.con)

    payload = {
        "regional_exposure": [asdict(r) for r in regional],
        "risk_factor_scan": [asdict(f) for f in factors],
        "severity_model": asdict(sev_model),
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reserve-engine",
        description="Actuarial claims reserving, DuckDB loss triangles, and severity risk engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("simulate", help="Generate a seeded claim-level dataset with exact ground truth.")
    p_sim.add_argument("--output-dir", default="outputs/sample_run")
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--start-year", type=int, default=2020)
    p_sim.add_argument("--n-years", type=int, default=6)
    p_sim.add_argument("--base-claims", type=int, default=350)
    p_sim.add_argument("--loss-ratio", type=float, default=0.65)
    p_sim.set_defaults(func=_cmd_simulate)

    p_tri = sub.add_parser("triangle", help="Build a cumulative loss triangle via DuckDB SQL.")
    p_tri.add_argument("--payments", required=True)
    p_tri.add_argument("--lob", default=None)
    p_tri.add_argument("--region", default=None)
    p_tri.set_defaults(func=_cmd_triangle)

    p_res = sub.add_parser("reserve", help="Run Chain-Ladder (Mack SE), Bornhuetter-Ferguson, and Cape Cod.")
    p_res.add_argument("--payments", required=True)
    p_res.add_argument("--exposures", default=None)
    p_res.add_argument("--ground-truth", default=None)
    p_res.add_argument("--elr", type=float, default=0.65, help="A priori expected loss ratio for BF.")
    p_res.add_argument("--lob", default=None)
    p_res.add_argument("--region", default=None)
    p_res.add_argument("--json-out", default=None)
    p_res.set_defaults(func=_cmd_reserve)

    p_risk = sub.add_parser("risk-report", help="Run regional exposure summary, BH-FDR scan, and severity model.")
    p_risk.add_argument("--payments", required=True)
    p_risk.add_argument("--json-out", default=None)
    p_risk.set_defaults(func=_cmd_risk_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
