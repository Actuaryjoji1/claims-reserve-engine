"""Regional claims exposure analytics, severity modelling vs. baseline, and BH-FDR risk scans."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
from scipy import stats


@dataclass
class RegionalSummaryRow:
    """Pending vs. settled claims summary for a geographic region."""

    region: str
    total_claims: int
    settled_claims: int
    pending_claims: int
    settlement_rate: float
    total_paid: float
    mean_claim_paid: float


@dataclass
class FactorTestResult:
    """Statistical test result for a candidate severity risk factor."""

    factor: str
    test_type: str
    statistic: float
    effect_size: float
    effect_size_metric: str
    p_value: float
    q_value_bh: float
    significant_fdr_05: bool


@dataclass
class SeverityModelResult:
    """Evaluation of log-severity ridge model compared against a do-nothing mean baseline."""

    n_train: int
    n_test: int
    model_rmse_log: float
    baseline_rmse_log: float
    rmse_improvement_pct: float
    r2_log: float
    feature_weights: dict[str, float]


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.asarray(p_values, dtype=float)
    order = np.argsort(p_arr)
    ranked_p = p_arr[order]
    ranks = np.arange(1, m + 1, dtype=float)

    adjusted = ranked_p * (m / ranks)
    # Enforce monotonicity from largest rank back to smallest
    for i in range(m - 2, -1, -1):
        adjusted[i] = min(adjusted[i], adjusted[i + 1])
    adjusted = np.clip(adjusted, 0.0, 1.0)

    q_values = np.empty(m, dtype=float)
    q_values[order] = adjusted
    return [float(x) for x in q_values]


def regional_exposure_summary(
    con: duckdb.DuckDBPyConnection,
    table_name: str = "claim_payments",
) -> list[RegionalSummaryRow]:
    """Aggregate pending vs. settled claim counts and paid severity by region in DuckDB SQL."""
    rows = con.execute(
        f"""
        WITH per_claim AS (
            SELECT
                claim_id,
                ANY_VALUE(region) AS region,
                ANY_VALUE(claim_status) AS claim_status,
                SUM(payment_amount) AS claim_paid
            FROM {table_name}
            GROUP BY claim_id
        )
        SELECT
            region,
            COUNT(*) AS total_claims,
            SUM(CASE WHEN claim_status = 'settled' THEN 1 ELSE 0 END) AS settled_claims,
            SUM(CASE WHEN claim_status != 'settled' THEN 1 ELSE 0 END) AS pending_claims,
            SUM(claim_paid) AS total_paid,
            AVG(claim_paid) AS mean_claim_paid
        FROM per_claim
        GROUP BY region
        ORDER BY total_paid DESC
        """
    ).fetchall()

    results: list[RegionalSummaryRow] = []
    for region, total, settled, pending, total_paid, mean_paid in rows:
        total_i = int(total)
        settled_i = int(settled)
        pending_i = int(pending)
        results.append(
            RegionalSummaryRow(
                region=str(region),
                total_claims=total_i,
                settled_claims=settled_i,
                pending_claims=pending_i,
                settlement_rate=round(settled_i / total_i, 4) if total_i > 0 else 0.0,
                total_paid=round(float(total_paid), 2),
                mean_claim_paid=round(float(mean_paid), 2),
            )
        )
    return results


def _load_claim_level_features(
    con: duckdb.DuckDBPyConnection,
    table_name: str = "claim_payments",
) -> list[tuple]:
    return con.execute(
        f"""
        SELECT
            claim_id,
            ANY_VALUE(region) AS region,
            ANY_VALUE(line_of_business) AS line_of_business,
            ANY_VALUE(policy_limit) AS policy_limit,
            ANY_VALUE(deductible) AS deductible,
            ANY_VALUE(tenure_years) AS tenure_years,
            ANY_VALUE(prior_claims) AS prior_claims,
            SUM(payment_amount) AS total_paid
        FROM {table_name}
        GROUP BY claim_id
        HAVING SUM(payment_amount) > 0
        ORDER BY claim_id
        """
    ).fetchall()


def risk_factor_scan(
    con: duckdb.DuckDBPyConnection,
    table_name: str = "claim_payments",
) -> list[FactorTestResult]:
    """Scan numeric and categorical risk factors against log-severity with BH-FDR correction."""
    rows = _load_claim_level_features(con, table_name)
    if len(rows) < 10:
        raise ValueError("At least 10 claims are required to run risk_factor_scan.")

    log_sev = np.log(np.array([float(r[7]) for r in rows], dtype=float))
    regions = [str(r[1]) for r in rows]
    lobs = [str(r[2]) for r in rows]
    numeric_cols = {
        "policy_limit": np.log(np.array([float(r[3]) for r in rows], dtype=float)),
        "deductible": np.log(np.array([float(r[4]) for r in rows], dtype=float)),
        "tenure_years": np.array([float(r[5]) for r in rows], dtype=float),
        "prior_claims": np.array([float(r[6]) for r in rows], dtype=float),
    }

    raw_tests: list[dict] = []

    # Numeric factors: Pearson correlation with effect size r
    for name, vals in numeric_cols.items():
        if np.std(vals) == 0.0:
            r_val, p_val = 0.0, 1.0
        else:
            res = stats.pearsonr(vals, log_sev)
            r_val, p_val = float(res.statistic), float(res.pvalue)
        raw_tests.append(
            {
                "factor": name,
                "test_type": "Pearson r (log-severity)",
                "statistic": r_val,
                "effect_size": r_val,
                "effect_size_metric": "pearson_r",
                "p_value": p_val,
            }
        )

    # Categorical factors: one-way ANOVA F-test with eta-squared effect size
    for name, labels in [("region", regions), ("line_of_business", lobs)]:
        unique_groups = sorted(set(labels))
        groups = [
            log_sev[[i for i, lbl in enumerate(labels) if lbl == g]] for g in unique_groups
        ]
        if len(groups) >= 2:
            f_stat, p_val = stats.f_oneway(*groups)
            grand_mean = float(np.mean(log_sev))
            ss_between = sum(len(g) * ((float(np.mean(g)) - grand_mean) ** 2) for g in groups)
            ss_total = float(np.sum((log_sev - grand_mean) ** 2))
            eta_sq = ss_between / ss_total if ss_total > 0.0 else 0.0
        else:
            f_stat, p_val, eta_sq = 0.0, 1.0, 0.0

        raw_tests.append(
            {
                "factor": name,
                "test_type": "One-way ANOVA (log-severity)",
                "statistic": float(f_stat),
                "effect_size": float(eta_sq),
                "effect_size_metric": "eta_squared",
                "p_value": float(p_val),
            }
        )

    q_vals = benjamini_hochberg([t["p_value"] for t in raw_tests])

    results: list[FactorTestResult] = []
    for item, qv in zip(raw_tests, q_vals):
        results.append(
            FactorTestResult(
                factor=item["factor"],
                test_type=item["test_type"],
                statistic=round(item["statistic"], 4),
                effect_size=round(item["effect_size"], 4),
                effect_size_metric=item["effect_size_metric"],
                p_value=float(f"{item['p_value']:.6g}"),
                q_value_bh=float(f"{qv:.6g}"),
                significant_fdr_05=qv < 0.05,
            )
        )
    return results


def fit_severity_model(
    con: duckdb.DuckDBPyConnection,
    table_name: str = "claim_payments",
    alpha: float = 1.0,
    test_fraction: float = 0.25,
    seed: int = 42,
) -> SeverityModelResult:
    """Fit a ridge-regularized log-severity model and score it against a mean baseline."""
    rows = _load_claim_level_features(con, table_name)
    n = len(rows)
    if n < 20:
        raise ValueError("At least 20 claims are required to fit the severity model.")

    regions = sorted({str(r[1]) for r in rows})
    lobs = sorted({str(r[2]) for r in rows})

    feature_names = (
        ["intercept", "log_policy_limit", "log_deductible", "tenure_years", "prior_claims"]
        + [f"region={reg}" for reg in regions[1:]]
        + [f"lob={lb}" for lb in lobs[1:]]
    )

    x_mat = np.zeros((n, len(feature_names)), dtype=float)
    y_vec = np.zeros(n, dtype=float)

    for idx, r in enumerate(rows):
        x_mat[idx, 0] = 1.0
        x_mat[idx, 1] = np.log(float(r[3]))
        x_mat[idx, 2] = np.log(float(r[4]))
        x_mat[idx, 3] = float(r[5])
        x_mat[idx, 4] = float(r[6])
        reg = str(r[1])
        lb = str(r[2])
        if reg in regions[1:]:
            x_mat[idx, 5 + regions[1:].index(reg)] = 1.0
        if lb in lobs[1:]:
            x_mat[idx, 5 + len(regions[1:]) + lobs[1:].index(lb)] = 1.0
        y_vec[idx] = np.log(float(r[7]))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = max(5, int(round(n * test_fraction)))
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]

    x_train, y_train = x_mat[train_idx], y_vec[train_idx]
    x_test, y_test = x_mat[test_idx], y_vec[test_idx]

    # Ridge normal equations (do not penalize intercept)
    penalty = np.eye(x_train.shape[1], dtype=float) * alpha
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y_train)

    preds = x_test @ weights
    baseline_pred = np.full_like(y_test, float(np.mean(y_train)))

    model_rmse = float(np.sqrt(np.mean((y_test - preds) ** 2)))
    baseline_rmse = float(np.sqrt(np.mean((y_test - baseline_pred) ** 2)))
    improvement = (
        ((baseline_rmse - model_rmse) / baseline_rmse) * 100.0 if baseline_rmse > 0.0 else 0.0
    )

    ss_res = float(np.sum((y_test - preds) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0

    return SeverityModelResult(
        n_train=len(train_idx),
        n_test=len(test_idx),
        model_rmse_log=round(model_rmse, 4),
        baseline_rmse_log=round(baseline_rmse, 4),
        rmse_improvement_pct=round(improvement, 2),
        r2_log=round(r2, 4),
        feature_weights={name: round(float(w), 4) for name, w in zip(feature_names, weights)},
    )
