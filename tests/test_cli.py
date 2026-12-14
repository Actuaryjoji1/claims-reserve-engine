"""End-to-end CLI workflow tests."""

import json
from pathlib import Path

from claims_reserve_engine.cli import main


def test_cli_full_pipeline(tmp_path: Path, capsys):
    sim_dir = tmp_path / "sim"
    reserve_json = tmp_path / "reserve_out.json"
    risk_json = tmp_path / "risk_out.json"

    assert main(["simulate", "--output-dir", str(sim_dir), "--seed", "42", "--n-years", "5", "--base-claims", "120"]) == 0
    assert main(["triangle", "--payments", str(sim_dir / "claim_payments.csv")]) == 0
    tri_out = capsys.readouterr().out
    assert "| AY \\ Lag |" in tri_out

    assert (
        main(
            [
                "reserve",
                "--payments",
                str(sim_dir / "claim_payments.csv"),
                "--exposures",
                str(sim_dir / "earned_premiums.csv"),
                "--ground-truth",
                str(sim_dir / "ground_truth.json"),
                "--json-out",
                str(reserve_json),
            ]
        )
        == 0
    )
    res_data = json.loads(reserve_json.read_text(encoding="utf-8"))
    methods = [m["method"] for m in res_data["methods"]]
    assert methods == ["Chain-Ladder (Mack)", "Bornhuetter-Ferguson", "Cape Cod"]
    assert "ground_truth_eval" in res_data["methods"][0]

    assert (
        main(
            [
                "risk-report",
                "--payments",
                str(sim_dir / "claim_payments.csv"),
                "--json-out",
                str(risk_json),
            ]
        )
        == 0
    )
    risk_data = json.loads(risk_json.read_text(encoding="utf-8"))
    assert len(risk_data["regional_exposure"]) == 5
    assert risk_data["severity_model"]["model_rmse_log"] < risk_data["severity_model"]["baseline_rmse_log"]
