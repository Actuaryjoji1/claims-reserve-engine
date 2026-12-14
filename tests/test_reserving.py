"""Tests for actuarial reserving methods against published textbook benchmarks."""

import numpy as np
import pytest

from claims_reserve_engine.reserving import (
    LossTriangle,
    bornhuetter_ferguson,
    cape_cod,
    chain_ladder,
    evaluate_against_ground_truth,
)

# Classic Taylor & Ashe (1983) / Mack (1993) 10x10 cumulative paid loss triangle
TAYLOR_ASHE_CUMULATIVE = np.array(
    [
        [357848, 1124788, 1735330, 2218270, 2745596, 3319994, 3466336, 3606286, 3833515, 3901463],
        [352118, 1236139, 2170033, 3353322, 3799067, 4120063, 4647867, 4914039, 5339085, np.nan],
        [290507, 1292306, 2218525, 3235179, 3985995, 4132918, 4628910, 4909315, np.nan, np.nan],
        [310608, 1418858, 2195047, 3757447, 4029929, 4381982, 4588268, np.nan, np.nan, np.nan],
        [443160, 1136350, 2128333, 2897821, 3402672, 3873311, np.nan, np.nan, np.nan, np.nan],
        [396132, 1333217, 2180715, 2985752, 3691712, np.nan, np.nan, np.nan, np.nan, np.nan],
        [440832, 1288463, 2419861, 3483130, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [359480, 1421128, 2864498, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [376686, 1363294, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [344014, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ],
    dtype=float,
)


def test_mack_chain_ladder_matches_published_taylor_ashe_benchmark():
    tri = LossTriangle(
        accident_years=list(range(1, 11)),
        dev_lags=list(range(10)),
        cumulative=TAYLOR_ASHE_CUMULATIVE,
    )
    res = chain_ladder(tri)

    # Mack (1993) published total reserve: 18,680,856; total Mack SE: 2,447,095
    assert res.total_reserve == pytest.approx(18_680_856.0, rel=1e-4)
    assert res.total_standard_error == pytest.approx(2_447_095.0, rel=1e-3)
    assert res.reserves[1] == 0.0
    assert res.standard_errors is not None
    assert res.standard_errors[1] == 0.0


def test_bornhuetter_ferguson_and_cape_cod_exact_identities():
    tri = LossTriangle(
        accident_years=[2021, 2022, 2023],
        dev_lags=[0, 1, 2],
        cumulative=np.array(
            [
                [100.0, 150.0, 180.0],
                [120.0, 180.0, np.nan],
                [140.0, np.nan, np.nan],
            ]
        ),
    )
    # Exact ATA factors: f0 = (150+180)/(100+120) = 1.5, f1 = 180/150 = 1.2
    # Exact CDFs: CDF[0] = 1.8, CDF[1] = 1.2, CDF[2] = 1.0
    eps = {2021: 300.0, 2022: 360.0, 2023: 420.0}

    bf = bornhuetter_ferguson(tri, eps, expected_loss_ratio=0.60)
    # 2021 mature -> reserve 0
    assert bf.reserves[2021] == pytest.approx(0.0, abs=1e-6)
    # 2022 pct_unreported = 1 - 1/1.2 = 1/6 -> reserve = 360 * 0.60 * (1/6) = 36.0
    assert bf.reserves[2022] == pytest.approx(36.0, abs=1e-2)
    # 2023 pct_unreported = 1 - 1/1.8 = 4/9 -> reserve = 420 * 0.60 * (4/9) = 112.0
    assert bf.reserves[2023] == pytest.approx(112.0, abs=1e-2)

    cc = cape_cod(tri, eps)
    # Used-up premium = 300/1.0 + 360/1.2 + 420/1.8 = 300 + 300 + 233.3333 = 833.3333
    # Latest total = 180 + 180 + 140 = 500 -> ELR_cc = 500 / 833.3333 = 0.60
    assert cc.expected_loss_ratio == pytest.approx(0.60, rel=1e-4)
    assert cc.total_reserve == pytest.approx(bf.total_reserve, abs=0.05)


def test_ground_truth_evaluation_metrics():
    tri = LossTriangle(
        accident_years=[2021, 2022],
        dev_lags=[0, 1],
        cumulative=np.array([[100.0, 150.0], [200.0, np.nan]]),
    )
    res = chain_ladder(tri)  # predicted reserve: 2021 -> 0, 2022 -> 100
    metrics = evaluate_against_ground_truth(res, {2021: 0.0, 2022: 120.0})

    assert metrics["total_predicted_reserve"] == 100.0
    assert metrics["total_actual_reserve"] == 120.0
    assert metrics["total_reserve_error"] == -20.0
    assert metrics["mae"] == 10.0
