from __future__ import annotations

import numpy as np
import pandas as pd

from spacex_falcon.evaluation import (
    backtest_model,
    best_learned_model,
    bootstrap_interval,
    calibration_table,
    expanding_windows,
    hardware_rule_probability,
    logistic_coefficients,
    run_split_comparison,
)
from spacex_falcon.features import ABLATION_FEATURES, DEPLOYMENT_FEATURES, REVEALS_OUTCOME


def test_expanding_windows_match_documented_backtest():
    assert expanding_windows(90) == [(40, 50), (50, 60), (60, 70), (70, 80), (80, 90)]


def test_experiment_suite_contains_models_and_ablations(experiment_results):
    models = set(experiment_results.comparison["Model"])
    assert models == {
        "Historical rate baseline",
        "Time only logistic",
        "Legs or grid fins rule",
        "Logistic regression",
        "Random forest",
        "Gradient boosting",
    }
    assert len(experiment_results.predictions) == 300
    assert len(experiment_results.ablations) == 7
    assert set(experiment_results.calibration["Model"]) == {
        "Logistic regression",
        "Calibrated logistic",
        "Logistic without class weights",
    }


def test_uncertainty_and_calibration_tables(experiment_results):
    logistic = experiment_results.predictions.loc[
        experiment_results.predictions["Model"] == "Logistic regression"
    ]
    lower, upper = bootstrap_interval(logistic, iterations=100)
    calibration = calibration_table(experiment_results.calibration_predictions)

    assert 0 <= lower <= upper <= 1
    assert set(calibration.columns) == {"Model", "Bin", "MeanPredicted", "ObservedRate"}


def test_interpretation_outputs_match_explicit_features(launch_data, experiment_results):
    coefficients = logistic_coefficients(launch_data)
    importance = experiment_results.importance

    assert {"Feature", "Coefficient", "AbsoluteCoefficient"} == set(coefficients.columns)
    assert len(importance) == 8
    assert importance["Feature"].is_unique


def test_no_feature_set_reveals_the_outcome():
    for features in [DEPLOYMENT_FEATURES, *ABLATION_FEATURES.values()]:
        assert not REVEALS_OUTCOME.intersection(features.columns), features.name


def test_hardware_rule_uses_past_landing_rates():
    train = pd.DataFrame(
        {
            "Legs": [True, True, False, False],
            "GridFins": [True, False, False, False],
            "Class": [1, 1, 1, 0],
        }
    )
    test = pd.DataFrame({"Legs": [False, False], "GridFins": [True, False]})

    np.testing.assert_allclose(hardware_rule_probability(train, test), [1.0, 0.5])


def test_simple_references_are_not_reported_as_the_best_model(experiment_results):
    best = best_learned_model(experiment_results.comparison)

    assert best["Model"] in {"Logistic regression", "Random forest", "Gradient boosting"}


def test_attempted_study_leaves_out_launches_without_an_attempt(launch_data, experiment_results):
    _folds, predictions = backtest_model(launch_data, "historical_rate", attempted_only=True)
    attempted = launch_data.loc[launch_data["Outcome"] != "None None", "FlightNumber"]

    assert set(predictions["FlightNumber"]) == {flight for flight in attempted if flight > 40}
    assert experiment_results.attempted["EvaluationSamples"].eq(len(predictions)).all()


def test_detection_counts_cover_every_prediction(experiment_results):
    detection = experiment_results.detection

    assert detection["Model"].is_unique
    totals = detection[["FailedLandings", "NoAttempt", "Landings"]].sum(axis=1)
    assert totals.eq(50).all()


def test_split_comparison_scores_three_settings(launch_data):
    table = run_split_comparison(launch_data, {"logistic_regression": 2})

    assert list(table["Training"]) == ["Shuffled", "Shuffled", "Time order"]
    assert table["BalancedAccuracy"].between(0, 1).all()
    assert table["Runs"].tolist() == [2, 2, 1]
    assert table["Lowest"].le(table["BalancedAccuracy"] + 1e-12).all()
