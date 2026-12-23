from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from spacex_falcon.evaluation import best_learned_model, model_row
from spacex_falcon.saved import FILES, MANIFEST, code_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def test_authored_notebooks_are_clean_case_studies():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert [path.name for path in notebooks] == [
        "01_exploratory_analysis.ipynb",
        "02_temporal_modeling.ipynb",
        "03_model_interpretation.ipynb",
    ]

    for path in notebooks:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "".join(
            "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else ""
            for cell in notebook["cells"]
        ).lower()
        assert "skills network" not in source
        assert "estimated time needed" not in source
        assert "task 1" not in source
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None
                assert cell["outputs"] == []
                code = "".join(cell["source"])
                compile(code, str(path), "exec")


def test_generated_report_contains_expected_experiments():
    comparison = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    assert len(comparison) == 6
    random_forest = best_learned_model(comparison)
    assert random_forest["Model"] == "Random forest"
    rule = model_row(comparison, "Legs or grid fins rule")
    baseline = model_row(comparison, "Historical rate baseline")
    assert rule["BalancedAccuracy"] == pytest.approx(0.727, abs=0.001)
    assert random_forest["BalancedAccuracy"] == pytest.approx(0.689, abs=0.001)
    assert random_forest["BalancedAccuracyCILow"] == pytest.approx(0.537, abs=0.001)
    assert random_forest["BalancedAccuracyCIHigh"] == pytest.approx(0.852, abs=0.001)
    assert baseline["BalancedAccuracy"] == pytest.approx(0.5)

    folds = pd.read_csv(ROOT / "reports" / "fold_metrics.csv")
    assert len(folds) == 30
    assert folds.groupby("Model")["Fold"].nunique().eq(5).all()

    assert (ROOT / "reports" / "model_card.md").exists()
    assert (ROOT / "reports" / "prediction_errors.csv").exists()
    for figure in ("model_comparison.html", "calibration.html", "ablation.html"):
        path = ROOT / "reports" / "figures" / figure
        assert path.exists()
        assert path.stat().st_size > 5_000


def test_saved_results_belong_to_the_current_code():
    manifest = json.loads((ROOT / "reports" / MANIFEST).read_text(encoding="utf-8"))

    assert manifest["code"] == code_fingerprint(), "Run python scripts/generate_report.py"
    for file_name in FILES.values():
        assert (ROOT / "reports" / file_name).exists()


def test_readme_table_matches_the_generated_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    comparison = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    for _, row in comparison.iterrows():
        line = (
            f"| {row['Model']} | {row['BalancedAccuracy']:.3f} "
            f"| [{row['BalancedAccuracyCILow']:.3f}, {row['BalancedAccuracyCIHigh']:.3f}] "
            f"| {row['BalancedAccuracyMean']:.3f} | {row['ROCAUC']:.3f} "
            f"| {row['Brier']:.3f} | {row['F1']:.3f} |"
        )
        assert line in readme


def test_label_breakdown_separates_failures_from_missing_attempts():
    outcomes = pd.read_csv(ROOT / "reports" / "outcome_breakdown.csv")
    launches = outcomes.groupby("OutcomeGroup")["Launches"].sum()

    assert launches.to_dict() == {
        "Landed": 60,
        "Lost before landing": 2,
        "No landing attempt": 19,
        "Tried and failed": 9,
    }


def test_course_notebooks_are_archived_outside_root():
    archived = list((ROOT / "archive" / "ibm_coursework").glob("*.ipynb"))
    assert len(archived) == 8
    assert not list(ROOT.glob("*.ipynb"))
