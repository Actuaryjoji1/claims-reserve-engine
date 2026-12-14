"""Actuarial claims reserving, DuckDB loss-triangle analytics, and severity risk engine."""

from claims_reserve_engine.reserving import (
    LossTriangle,
    ReserveResult,
    bornhuetter_ferguson,
    cape_cod,
    chain_ladder,
    evaluate_against_ground_truth,
)
from claims_reserve_engine.risk_model import (
    FactorTestResult,
    RegionalSummaryRow,
    SeverityModelResult,
    benjamini_hochberg,
    fit_severity_model,
    regional_exposure_summary,
    risk_factor_scan,
)
from claims_reserve_engine.simulator import (
    SimulationConfig,
    SimulationOutput,
    simulate_claims_portfolio,
)
from claims_reserve_engine.warehouse import (
    ClaimsWarehouse,
    ValidationReport,
    detect_file_format,
)

__all__ = [
    "ClaimsWarehouse",
    "FactorTestResult",
    "LossTriangle",
    "RegionalSummaryRow",
    "ReserveResult",
    "SeverityModelResult",
    "SimulationConfig",
    "SimulationOutput",
    "ValidationReport",
    "benjamini_hochberg",
    "bornhuetter_ferguson",
    "cape_cod",
    "chain_ladder",
    "detect_file_format",
    "evaluate_against_ground_truth",
    "fit_severity_model",
    "regional_exposure_summary",
    "risk_factor_scan",
    "simulate_claims_portfolio",
]
