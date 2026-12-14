# claims-reserve-engine

A reproducible, DuckDB-backed Python library and CLI for **Property & Casualty (P&C) actuarial claims reserving**, **SQL loss-triangle analytics**, and **claim-level severity risk modelling**.

Built as a production-style system rather than one-off notebooks: every ingestion step validates data integrity, compiles loss triangles directly in DuckDB SQL, benchmarks reserving methods against exact simulated ground truth, and evaluates predictive models against a do-nothing baseline with Benjamini-Hochberg FDR-corrected statistical diagnostics.

---

## Features

- **Seeded Claim-Level Simulator (`simulator.py`)**
  - Generates reproducible P&C insurance portfolios across accident years, development lags, lines of business (`Motor`, `Property`, `Liability`, `Commercial`), and geographic regions (`Nairobi`, `Mombasa`, `Kisumu`, `Nakuru`, `Eldoret`).
  - Separates observed payments (`payment_year <= valuation_year`) from future unobserved payments to provide **exact ground-truth ultimate losses and IBNR reserves**.
- **Out-of-Core DuckDB Warehouse (`warehouse.py`)**
  - Detects CSV, Parquet, and DuckDB inputs by **file signature (magic bytes)** rather than file extension, attaching external DuckDB sources `READ_ONLY`.
  - Runs SQL data-integrity checks (negative payments, payment/report dates preceding accident dates, missing claim IDs, duplicate payment IDs).
  - Compiles cumulative loss development triangles directly in DuckDB SQL (`generate_series` + window functions).
- **Actuarial Reserving Methods (`reserving.py`)**
  - **Chain-Ladder with Mack (1993) Standard Errors** — volume-weighted age-to-age factors, cumulative development factors, per-year and total distribution-free Mack prediction standard errors (including cross-year parameter covariance). Verified against the published Taylor & Ashe (1983) / Mack (1993) benchmark triangle.
  - **Bornhuetter-Ferguson (BF)** — stabilizes immature accident years using earned premiums and an *a priori* expected loss ratio.
  - **Cape Cod (Stanard-Bühlmann)** — estimates the expected loss ratio endogenously from used-up earned premium.
- **Regional Exposure & Severity Risk Analytics (`risk_model.py`)**
  - SQL-aggregated **regional pending vs. settled** claim counts, settlement rates, and paid severity.
  - **Risk factor scan** reporting effect sizes (`pearson_r`, `eta_squared`) alongside raw p-values and **Benjamini-Hochberg FDR-adjusted q-values**.
  - **Ridge-regularized log-severity model** evaluated out-of-sample against a **do-nothing mean baseline** (`RMSE`, `% improvement`, `R²`).

---

## Architecture

```
claims-reserve-engine/
├── src/claims_reserve_engine/
│   ├── simulator.py    # Seeded claim-level generator + exact ground truth
│   ├── warehouse.py    # DuckDB ingestion, magic-byte detection, SQL triangles
│   ├── reserving.py    # Chain-Ladder (Mack SE), Bornhuetter-Ferguson, Cape Cod
│   ├── risk_model.py   # Regional exposure, BH-FDR risk scan, severity model
│   └── cli.py          # Reproducible CLI entry point (reserve-engine)
├── tests/              # Automated pytest suite (unit, benchmark, & E2E CLI)
├── pyproject.toml
└── .github/workflows/ci.yml
```

---

## Quickstart

### 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the Full Pipeline via CLI

```bash
# 1. Generate a seeded claim-level dataset + exact ground truth
reserve-engine simulate --output-dir outputs/demo --seed 42 --n-years 6 --base-claims 350

# 2. Compile and inspect the cumulative loss development triangle in DuckDB SQL
reserve-engine triangle --payments outputs/demo/claim_payments.csv

# 3. Run Chain-Ladder (Mack SE), Bornhuetter-Ferguson, and Cape Cod vs. ground truth
reserve-engine reserve \
  --payments outputs/demo/claim_payments.csv \
  --exposures outputs/demo/earned_premiums.csv \
  --ground-truth outputs/demo/ground_truth.json \
  --elr 0.65

# 4. Run regional pending/settled summary, BH-FDR risk scan, and severity model
reserve-engine risk-report --payments outputs/demo/claim_payments.csv
```

### 3. Run the Automated Test Suite

```bash
pytest -v
```

---

## Author

**George Mutie** — Data Scientist & AI Engineer (BSc Actuarial Science)  
GitHub: [Actuaryjoji1](https://github.com/Actuaryjoji1)
