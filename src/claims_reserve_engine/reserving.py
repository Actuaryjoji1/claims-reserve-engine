"""Actuarial claims reserving methods: Chain-Ladder (Mack SE), Bornhuetter-Ferguson, and Cape Cod."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LossTriangle:
    """Cumulative paid/incurred loss development triangle."""

    accident_years: list[int]
    dev_lags: list[int]
    cumulative: np.ndarray  # shape (n_years, n_lags), NaN in unobserved lower triangle

    def __post_init__(self) -> None:
        self.cumulative = np.asarray(self.cumulative, dtype=float)
        if self.cumulative.ndim != 2:
            raise ValueError("LossTriangle.cumulative must be a 2D array.")
        if self.cumulative.shape != (len(self.accident_years), len(self.dev_lags)):
            raise ValueError("Shape mismatch between cumulative matrix and axis labels.")

    @property
    def n_years(self) -> int:
        return len(self.accident_years)

    @property
    def n_lags(self) -> int:
        return len(self.dev_lags)

    def latest_diagonal(self) -> np.ndarray:
        """Return the latest observed cumulative value for each accident year."""
        latest = np.zeros(self.n_years, dtype=float)
        for i in range(self.n_years):
            valid = np.where(~np.isnan(self.cumulative[i]))[0]
            if len(valid) == 0:
                raise ValueError(f"Accident year {self.accident_years[i]} has no observed values.")
            latest[i] = float(self.cumulative[i, valid[-1]])
        return latest

    def latest_lag_indices(self) -> list[int]:
        """Return the column index of the latest observed lag for each accident year."""
        indices: list[int] = []
        for i in range(self.n_years):
            valid = np.where(~np.isnan(self.cumulative[i]))[0]
            indices.append(int(valid[-1]))
        return indices

    def format_markdown(self) -> str:
        """Render the cumulative triangle as a clean Markdown table."""
        headers = ["AY \\ Lag"] + [str(lag) for lag in self.dev_lags]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for i, ay in enumerate(self.accident_years):
            cells = [str(ay)]
            for j in range(self.n_lags):
                val = self.cumulative[i, j]
                cells.append("" if np.isnan(val) else f"{val:,.2f}")
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)


@dataclass
class ReserveResult:
    """Output of a reserving model across accident years."""

    method: str
    accident_years: list[int]
    latest_paid: dict[int, float]
    ultimates: dict[int, float]
    reserves: dict[int, float]
    age_to_age_factors: list[float]
    cumulative_factors: list[float]
    standard_errors: dict[int, float] | None = None
    total_standard_error: float | None = None
    expected_loss_ratio: float | None = None

    @property
    def total_latest_paid(self) -> float:
        return float(sum(self.latest_paid.values()))

    @property
    def total_ultimate(self) -> float:
        return float(sum(self.ultimates.values()))

    @property
    def total_reserve(self) -> float:
        return float(sum(self.reserves.values()))


def _compute_development_factors(triangle: LossTriangle) -> tuple[np.ndarray, np.ndarray]:
    """Compute volume-weighted age-to-age factors and cumulative development factors (CDFs)."""
    c = triangle.cumulative
    n_lags = triangle.n_lags
    ata = np.ones(max(0, n_lags - 1), dtype=float)

    for k in range(n_lags - 1):
        valid = (~np.isnan(c[:, k])) & (~np.isnan(c[:, k + 1]))
        denom = float(np.sum(c[valid, k]))
        numer = float(np.sum(c[valid, k + 1]))
        if denom <= 0.0:
            ata[k] = 1.0
        else:
            ata[k] = numer / denom

    # CDF[k] projects from lag k to ultimate (lag n_lags - 1)
    cdfs = np.ones(n_lags, dtype=float)
    for k in range(n_lags - 2, -1, -1):
        cdfs[k] = cdfs[k + 1] * ata[k]

    return ata, cdfs


def _mack_sigma_sq(c: np.ndarray, ata: np.ndarray) -> np.ndarray:
    """Estimate Mack (1993) variance parameters sigma_k^2 for each development transition."""
    n_lags = c.shape[1]
    sigma_sq = np.zeros(max(0, n_lags - 1), dtype=float)

    for k in range(n_lags - 2):
        valid = (~np.isnan(c[:, k])) & (~np.isnan(c[:, k + 1])) & (c[:, k] > 0.0)
        n_obs = int(np.sum(valid))
        if n_obs > 1:
            ratios = c[valid, k + 1] / c[valid, k]
            sigma_sq[k] = float(np.sum(c[valid, k] * ((ratios - ata[k]) ** 2)) / (n_obs - 1))

    # Tail variance estimator for the final transition k = n_lags - 2 (Mack 1993)
    if n_lags >= 4:
        s_prev2 = sigma_sq[n_lags - 4]
        s_prev1 = sigma_sq[n_lags - 3]
        if s_prev2 > 0.0:
            sigma_sq[n_lags - 2] = min((s_prev1**2) / s_prev2, min(s_prev2, s_prev1))
        else:
            sigma_sq[n_lags - 2] = min(s_prev2, s_prev1)
    elif n_lags == 3:
        sigma_sq[1] = sigma_sq[0]

    return sigma_sq


def chain_ladder(triangle: LossTriangle) -> ReserveResult:
    """Run volume-weighted Chain-Ladder with Mack (1993) distribution-free standard errors."""
    c = triangle.cumulative
    ata, cdfs = _compute_development_factors(triangle)
    latest_vals = triangle.latest_diagonal()
    latest_lags = triangle.latest_lag_indices()
    n_years = triangle.n_years
    n_lags = triangle.n_lags

    # Complete the projected full cumulative matrix for Mack SE calculation
    completed = c.copy()
    for i in range(n_years):
        for k in range(latest_lags[i], n_lags - 1):
            completed[i, k + 1] = completed[i, k] * ata[k]

    sigma_sq = _mack_sigma_sq(c, ata)

    # Precompute column sums S_k = sum_{j observed at k and k+1} C_{j,k}
    col_sums = np.zeros(max(0, n_lags - 1), dtype=float)
    for k in range(n_lags - 1):
        valid = (~np.isnan(c[:, k])) & (~np.isnan(c[:, k + 1]))
        col_sums[k] = float(np.sum(c[valid, k]))

    per_year_mse = np.zeros(n_years, dtype=float)
    for i in range(n_years):
        start_k = latest_lags[i]
        if start_k >= n_lags - 1:
            per_year_mse[i] = 0.0
            continue
        ult_i = completed[i, n_lags - 1]
        inner = 0.0
        for k in range(start_k, n_lags - 1):
            if ata[k] > 0.0 and completed[i, k] > 0.0 and col_sums[k] > 0.0:
                inner += (sigma_sq[k] / (ata[k] ** 2)) * (
                    (1.0 / completed[i, k]) + (1.0 / col_sums[k])
                )
        per_year_mse[i] = (ult_i**2) * inner

    # Total reserve MSE including cross-year parameter estimation covariance
    total_mse = 0.0
    for i in range(n_years):
        total_mse += per_year_mse[i]
        start_k = latest_lags[i]
        if start_k >= n_lags - 1:
            continue
        ult_i = completed[i, n_lags - 1]
        future_ults = float(np.sum(completed[i + 1 :, n_lags - 1]))
        if future_ults <= 0.0:
            continue
        cov_sum = 0.0
        for k in range(start_k, n_lags - 1):
            if ata[k] > 0.0 and col_sums[k] > 0.0:
                cov_sum += (sigma_sq[k] / (ata[k] ** 2)) / col_sums[k]
        total_mse += 2.0 * ult_i * future_ults * cov_sum

    latest_dict: dict[int, float] = {}
    ult_dict: dict[int, float] = {}
    res_dict: dict[int, float] = {}
    se_dict: dict[int, float] = {}

    for i, ay in enumerate(triangle.accident_years):
        latest_i = float(latest_vals[i])
        ult_i = float(completed[i, n_lags - 1])
        latest_dict[ay] = round(latest_i, 2)
        ult_dict[ay] = round(ult_i, 2)
        res_dict[ay] = round(ult_i - latest_i, 2)
        se_dict[ay] = round(float(np.sqrt(max(0.0, per_year_mse[i]))), 2)

    return ReserveResult(
        method="Chain-Ladder (Mack)",
        accident_years=list(triangle.accident_years),
        latest_paid=latest_dict,
        ultimates=ult_dict,
        reserves=res_dict,
        age_to_age_factors=[round(float(x), 6) for x in ata],
        cumulative_factors=[round(float(x), 6) for x in cdfs],
        standard_errors=se_dict,
        total_standard_error=round(float(np.sqrt(max(0.0, total_mse))), 2),
    )


def bornhuetter_ferguson(
    triangle: LossTriangle,
    earned_premiums: dict[int, float],
    expected_loss_ratio: float,
) -> ReserveResult:
    """Run Bornhuetter-Ferguson reserving using an a priori expected loss ratio."""
    if expected_loss_ratio <= 0.0:
        raise ValueError("expected_loss_ratio must be positive.")

    ata, cdfs = _compute_development_factors(triangle)
    latest_vals = triangle.latest_diagonal()
    latest_lags = triangle.latest_lag_indices()

    latest_dict: dict[int, float] = {}
    ult_dict: dict[int, float] = {}
    res_dict: dict[int, float] = {}

    for i, ay in enumerate(triangle.accident_years):
        if ay not in earned_premiums:
            raise KeyError(f"Missing earned premium for accident year {ay}.")
        ep_i = float(earned_premiums[ay])
        latest_i = float(latest_vals[i])
        cdf_i = float(cdfs[latest_lags[i]])
        pct_unreported = max(0.0, 1.0 - (1.0 / cdf_i))
        reserve_i = ep_i * expected_loss_ratio * pct_unreported
        ult_i = latest_i + reserve_i

        latest_dict[ay] = round(latest_i, 2)
        res_dict[ay] = round(reserve_i, 2)
        ult_dict[ay] = round(ult_i, 2)

    return ReserveResult(
        method="Bornhuetter-Ferguson",
        accident_years=list(triangle.accident_years),
        latest_paid=latest_dict,
        ultimates=ult_dict,
        reserves=res_dict,
        age_to_age_factors=[round(float(x), 6) for x in ata],
        cumulative_factors=[round(float(x), 6) for x in cdfs],
        expected_loss_ratio=round(float(expected_loss_ratio), 6),
    )


def cape_cod(
    triangle: LossTriangle,
    earned_premiums: dict[int, float],
) -> ReserveResult:
    """Run Stanard-Buhlmann Cape Cod reserving with endogenous expected loss ratio."""
    _, cdfs = _compute_development_factors(triangle)
    latest_vals = triangle.latest_diagonal()
    latest_lags = triangle.latest_lag_indices()

    used_up_premium = 0.0
    total_latest = 0.0
    for i, ay in enumerate(triangle.accident_years):
        if ay not in earned_premiums:
            raise KeyError(f"Missing earned premium for accident year {ay}.")
        cdf_i = float(cdfs[latest_lags[i]])
        used_up_premium += float(earned_premiums[ay]) / cdf_i
        total_latest += float(latest_vals[i])

    if used_up_premium <= 0.0:
        raise ValueError("Total used-up earned premium must be positive.")

    elr_cc = total_latest / used_up_premium
    bf_res = bornhuetter_ferguson(triangle, earned_premiums, expected_loss_ratio=elr_cc)
    bf_res.method = "Cape Cod"
    return bf_res


def evaluate_against_ground_truth(
    result: ReserveResult,
    ground_truth_reserves: dict[int, float],
) -> dict[str, float]:
    """Benchmark a reserving method against known ground-truth reserves."""
    ays = [ay for ay in result.accident_years if ay in ground_truth_reserves]
    preds = np.array([result.reserves[ay] for ay in ays], dtype=float)
    actuals = np.array([ground_truth_reserves[ay] for ay in ays], dtype=float)
    errors = preds - actuals

    total_actual = float(np.sum(actuals))
    total_pred = float(np.sum(preds))
    rel_bias_pct = ((total_pred - total_actual) / total_actual * 100.0) if total_actual > 0.0 else 0.0

    return {
        "rmse": round(float(np.sqrt(np.mean(errors**2))), 2),
        "mae": round(float(np.mean(np.abs(errors))), 2),
        "total_predicted_reserve": round(total_pred, 2),
        "total_actual_reserve": round(total_actual, 2),
        "total_reserve_error": round(total_pred - total_actual, 2),
        "relative_bias_pct": round(rel_bias_pct, 2),
    }
