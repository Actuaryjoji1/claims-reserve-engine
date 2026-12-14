"""Seeded claim-level P&C insurance simulator with exact ground-truth ultimates."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REGIONS: tuple[str, ...] = ("Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret")
LINES_OF_BUSINESS: tuple[str, ...] = ("Motor", "Property", "Liability", "Commercial")

# Multiplicative severity factors so statistical risk scans detect real signal
_REGION_SEVERITY_FACTOR: dict[str, float] = {
    "Nairobi": 1.28,
    "Mombasa": 1.12,
    "Kisumu": 0.94,
    "Nakuru": 0.90,
    "Eldoret": 0.85,
}
_REGION_WEIGHTS = np.array([0.36, 0.22, 0.16, 0.14, 0.12], dtype=float)

_LOB_PARAMS: dict[str, dict[str, Any]] = {
    "Motor": {
        "weight": 0.42,
        "log_mean": 7.4,
        "log_sd": 0.65,
        "dev_weights": np.array([0.55, 0.25, 0.12, 0.05, 0.02, 0.01]),
    },
    "Property": {
        "weight": 0.26,
        "log_mean": 8.0,
        "log_sd": 0.75,
        "dev_weights": np.array([0.42, 0.28, 0.15, 0.08, 0.05, 0.02]),
    },
    "Liability": {
        "weight": 0.18,
        "log_mean": 8.3,
        "log_sd": 0.85,
        "dev_weights": np.array([0.20, 0.24, 0.22, 0.16, 0.11, 0.07]),
    },
    "Commercial": {
        "weight": 0.14,
        "log_mean": 8.6,
        "log_sd": 0.80,
        "dev_weights": np.array([0.30, 0.26, 0.18, 0.13, 0.08, 0.05]),
    },
}


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for a reproducible claim-level portfolio simulation."""

    seed: int = 42
    start_year: int = 2020
    n_years: int = 6
    base_claims_per_year: int = 350
    annual_growth_rate: float = 0.06
    annual_inflation_rate: float = 0.05
    target_loss_ratio: float = 0.65


@dataclass
class SimulationOutput:
    """Simulated payments, exposures, and exact ground-truth ultimate losses."""

    config: SimulationConfig
    valuation_year: int
    payments: list[dict[str, Any]]
    exposures: list[dict[str, Any]]
    ground_truth_ultimates: dict[int, float]
    ground_truth_observed: dict[int, float]
    ground_truth_reserves: dict[int, float]

    def write_to_dir(self, output_dir: str | Path) -> dict[str, Path]:
        """Write observed payments, exposures, and ground truth to CSV/JSON files."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        payments_path = out / "claim_payments.csv"
        exposures_path = out / "earned_premiums.csv"
        truth_path = out / "ground_truth.json"

        payment_fields = [
            "payment_id",
            "claim_id",
            "accident_year",
            "report_year",
            "payment_year",
            "dev_lag",
            "region",
            "line_of_business",
            "claim_status",
            "policy_limit",
            "deductible",
            "tenure_years",
            "prior_claims",
            "payment_amount",
        ]
        with payments_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=payment_fields)
            writer.writeheader()
            writer.writerows(self.payments)

        exposure_fields = ["accident_year", "earned_premium", "claim_count"]
        with exposures_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=exposure_fields)
            writer.writeheader()
            writer.writerows(self.exposures)

        truth_payload = {
            "config": asdict(self.config),
            "valuation_year": self.valuation_year,
            "ground_truth_ultimates": {str(k): round(v, 2) for k, v in self.ground_truth_ultimates.items()},
            "ground_truth_observed": {str(k): round(v, 2) for k, v in self.ground_truth_observed.items()},
            "ground_truth_reserves": {str(k): round(v, 2) for k, v in self.ground_truth_reserves.items()},
            "total_ground_truth_reserve": round(sum(self.ground_truth_reserves.values()), 2),
        }
        truth_path.write_text(json.dumps(truth_payload, indent=2), encoding="utf-8")

        return {
            "payments": payments_path,
            "exposures": exposures_path,
            "ground_truth": truth_path,
        }


def simulate_claims_portfolio(config: SimulationConfig | None = None) -> SimulationOutput:
    """Generate a seeded claim-level portfolio with exact known ground-truth reserves.

    Only payments with ``payment_year <= valuation_year`` are included in the
    observed ``payments`` list, while future payments (``payment_year > valuation_year``)
    contribute to ``ground_truth_ultimates`` and ``ground_truth_reserves``.
    """
    cfg = config or SimulationConfig()
    if cfg.n_years < 2:
        raise ValueError("n_years must be at least 2 to form a loss triangle.")

    rng = np.random.default_rng(cfg.seed)
    valuation_year = cfg.start_year + cfg.n_years - 1

    lob_names = list(_LOB_PARAMS.keys())
    lob_weights = np.array([_LOB_PARAMS[name]["weight"] for name in lob_names], dtype=float)
    lob_weights = lob_weights / lob_weights.sum()

    observed_payments: list[dict[str, Any]] = []
    exposures: list[dict[str, Any]] = []
    ground_truth_ultimates: dict[int, float] = {}
    ground_truth_observed: dict[int, float] = {}
    ground_truth_reserves: dict[int, float] = {}

    claim_counter = 1
    payment_counter = 1

    for year_idx in range(cfg.n_years):
        ay = cfg.start_year + year_idx
        expected_count = cfg.base_claims_per_year * ((1.0 + cfg.annual_growth_rate) ** year_idx)
        n_claims = int(rng.poisson(expected_count))
        inflation_factor = (1.0 + cfg.annual_inflation_rate) ** year_idx

        ay_ultimate = 0.0
        ay_observed = 0.0

        regions = rng.choice(REGIONS, size=n_claims, p=_REGION_WEIGHTS)
        lobs = rng.choice(lob_names, size=n_claims, p=lob_weights)
        tenures = rng.integers(1, 15, size=n_claims)
        prior_claims = rng.poisson(0.55, size=n_claims)
        deductibles = rng.choice(np.array([500.0, 1000.0, 2500.0, 5000.0]), size=n_claims)
        policy_limits = rng.choice(np.array([50_000.0, 100_000.0, 250_000.0, 500_000.0]), size=n_claims)

        for i in range(n_claims):
            region = str(regions[i])
            lob = str(lobs[i])
            lob_cfg = _LOB_PARAMS[lob]

            # Severity depends on LOB, region, prior claims, and tenure (with noise)
            log_mu = (
                lob_cfg["log_mean"]
                + np.log(_REGION_SEVERITY_FACTOR[region])
                + 0.14 * float(prior_claims[i])
                - 0.015 * float(tenures[i])
                + np.log(inflation_factor)
            )
            raw_severity = float(rng.lognormal(mean=log_mu, sigma=lob_cfg["log_sd"]))
            ultimate_claim = max(150.0, min(raw_severity, float(policy_limits[i])))

            # Build normalized development payment profile matching n_years lags
            base_dev = lob_cfg["dev_weights"]
            if len(base_dev) >= cfg.n_years:
                dev_probs = base_dev[: cfg.n_years].copy()
            else:
                tail = np.full(cfg.n_years - len(base_dev), 0.005)
                dev_probs = np.concatenate([base_dev, tail])
            dev_probs = dev_probs / dev_probs.sum()

            # Perturb claim-level payment timing using a Dirichlet draw
            alpha = np.maximum(dev_probs * 18.0, 0.25)
            tranche_shares = rng.dirichlet(alpha)

            # Determine reporting lag (0 or 1, occasionally 2 for Liability)
            report_lag = 0
            if lob == "Liability" and rng.random() < 0.28:
                report_lag = min(int(rng.choice([1, 2], p=[0.75, 0.25])), cfg.n_years - 1)
            elif rng.random() < 0.10:
                report_lag = min(1, cfg.n_years - 1)

            # Shift any payment before reporting into the report lag
            if report_lag > 0:
                tranche_shares[report_lag] += tranche_shares[:report_lag].sum()
                tranche_shares[:report_lag] = 0.0

            report_year = ay + report_lag
            claim_payments = ultimate_claim * tranche_shares

            # A claim is "settled" at valuation_year if >97% of its ultimate has been paid
            obs_lags = [lag for lag in range(cfg.n_years) if ay + lag <= valuation_year]
            paid_by_val = float(sum(claim_payments[lag] for lag in obs_lags))
            status_at_val = "settled" if (paid_by_val / ultimate_claim) >= 0.97 else "pending"

            ay_ultimate += ultimate_claim
            ay_observed += paid_by_val

            claim_id = f"CLM-{ay}-{claim_counter:06d}"
            claim_counter += 1

            for lag in obs_lags:
                amt = round(float(claim_payments[lag]), 2)
                if amt <= 0.0:
                    continue
                observed_payments.append(
                    {
                        "payment_id": payment_counter,
                        "claim_id": claim_id,
                        "accident_year": ay,
                        "report_year": report_year,
                        "payment_year": ay + lag,
                        "dev_lag": lag,
                        "region": region,
                        "line_of_business": lob,
                        "claim_status": status_at_val,
                        "policy_limit": float(policy_limits[i]),
                        "deductible": float(deductibles[i]),
                        "tenure_years": int(tenures[i]),
                        "prior_claims": int(prior_claims[i]),
                        "payment_amount": amt,
                    }
                )
                payment_counter += 1

        # Earned premium anchored to expected loss ratio with realistic pricing noise
        ep_noise = float(rng.normal(1.0, 0.04))
        earned_premium = round((ay_ultimate / cfg.target_loss_ratio) * max(0.85, ep_noise), 2)

        exposures.append(
            {
                "accident_year": ay,
                "earned_premium": earned_premium,
                "claim_count": n_claims,
            }
        )
        ground_truth_ultimates[ay] = round(ay_ultimate, 2)
        ground_truth_observed[ay] = round(ay_observed, 2)
        ground_truth_reserves[ay] = round(ay_ultimate - ay_observed, 2)

    return SimulationOutput(
        config=cfg,
        valuation_year=valuation_year,
        payments=observed_payments,
        exposures=exposures,
        ground_truth_ultimates=ground_truth_ultimates,
        ground_truth_observed=ground_truth_observed,
        ground_truth_reserves=ground_truth_reserves,
    )
