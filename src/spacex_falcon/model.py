"""Deployment model training and explicit prediction records."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd
from sklearn.base import BaseEstimator

from spacex_falcon.evaluation import backtest_model, build_model, summarize_backtest
from spacex_falcon.features import DEPLOYMENT_FEATURES

MODEL_FEATURES = DEPLOYMENT_FEATURES.columns

# The backtest never predicts further ahead than this many launches.
TEST_WINDOW = 10


@dataclass(frozen=True)
class ModelReport:
    """Aggregate metrics from expanding window temporal evaluation."""

    folds: int
    evaluation_samples: int
    accuracy: float
    balanced_accuracy: float
    balanced_accuracy_ci_low: float
    balanced_accuracy_ci_high: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    brier: float
    log_loss: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def train_temporal_model(data: pd.DataFrame) -> tuple[BaseEstimator, ModelReport]:
    """Backtest logistic probabilities, then fit the deployment model on all records."""
    folds, predictions = backtest_model(data, "logistic_regression", DEPLOYMENT_FEATURES)
    summary = summarize_backtest(folds, predictions)
    report = ModelReport(
        folds=int(summary["Folds"]),
        evaluation_samples=int(summary["EvaluationSamples"]),
        accuracy=float(summary["Accuracy"]),
        balanced_accuracy=float(summary["BalancedAccuracy"]),
        balanced_accuracy_ci_low=float(summary["BalancedAccuracyCILow"]),
        balanced_accuracy_ci_high=float(summary["BalancedAccuracyCIHigh"]),
        precision=float(summary["Precision"]),
        recall=float(summary["Recall"]),
        f1=float(summary["F1"]),
        roc_auc=float(summary["ROCAUC"]),
        brier=float(summary["Brier"]),
        log_loss=float(summary["LogLoss"]),
    )
    model = build_model("logistic_regression", DEPLOYMENT_FEATURES)
    model.fit(data[MODEL_FEATURES], data["Class"])
    return model, report


def input_problems(
    *, flight_number: float | None, payload_mass: float | None, booster_flight_count: float | None
) -> list[str]:
    """Explain why a launch cannot be scored. An empty list means that it can."""
    problems = []
    if flight_number is None or flight_number < 1 or not float(flight_number).is_integer():
        problems.append("The launch number must be a whole number from 1.")
    if payload_mass is None or not 0 <= payload_mass < float("inf"):
        problems.append("The payload mass must be 0 kg or more.")
    if (
        booster_flight_count is None
        or booster_flight_count < 1
        or not float(booster_flight_count).is_integer()
    ):
        problems.append(
            "The booster flight count must be a whole number from 1, because it includes this "
            "launch."
        )
    return problems


def extrapolation_warnings(
    data: pd.DataFrame,
    *,
    flight_number: float,
    payload_mass: float,
    booster_flight_count: float,
    orbit: str,
    launch_site: str,
) -> list[str]:
    """List the ways in which a launch lies outside the launches the model learned from."""
    warnings = []
    last_flight = int(data["FlightNumber"].max())
    if flight_number > last_flight + TEST_WINDOW:
        warnings.append(
            f"launch {flight_number:.0f} is more than {TEST_WINDOW} launches after the last one "
            f"in the data ({last_flight})"
        )
    low, high = data["PayloadMass"].min(), data["PayloadMass"].max()
    if not low <= payload_mass <= high:
        warnings.append(f"the data only holds payloads from {low:,.0f} to {high:,.0f} kg")
    most_flights = int(data["Flights"].max())
    if booster_flight_count > most_flights:
        warnings.append(f"no booster in the data has flown more than {most_flights} times")
    seen = data["Orbit"].eq(orbit) & data["LaunchSite"].eq(launch_site)
    if not seen.any():
        warnings.append(f"no launch in the data went from {launch_site} to {orbit}")
    return warnings


def prediction_record(
    *,
    flight_number: float,
    payload_mass: float,
    booster_flight_count: float,
    orbit: str,
    launch_site: str,
    grid_fins: bool,
    legs: bool,
) -> pd.DataFrame:
    """Create the feature vector for one launch.

    ``booster_flight_count`` includes the launch itself, as in the source data, so a new booster
    has a count of 1. A booster is reused exactly when its count is above 1.
    """
    record = {
        "FlightNumber": flight_number,
        "PayloadMass": payload_mass,
        "Flights": booster_flight_count,
        "GridFins": grid_fins,
        "Reused": booster_flight_count > 1,
        "Legs": legs,
        "Orbit": orbit,
        "LaunchSite": launch_site,
    }
    return pd.DataFrame([record], columns=MODEL_FEATURES)
