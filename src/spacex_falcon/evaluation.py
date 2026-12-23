"""Temporal experiments, uncertainty estimates, and diagnostic analysis."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from spacex_falcon.features import (
    ABLATION_FEATURES,
    DEPLOYMENT_FEATURES,
    TIME_ONLY,
    FeatureSpec,
)
from spacex_falcon.outcomes import FAILED, LANDED, NO_ATTEMPT, landing_attempted, outcome_group


@dataclass(frozen=True)
class ExperimentResults:
    """Tables produced by the complete temporal study."""

    comparison: pd.DataFrame
    folds: pd.DataFrame
    predictions: pd.DataFrame
    ablations: pd.DataFrame
    calibration: pd.DataFrame
    calibration_predictions: pd.DataFrame
    importance: pd.DataFrame
    detection: pd.DataFrame
    attempted: pd.DataFrame


MODEL_LABELS = {
    "historical_rate": "Historical rate baseline",
    "time_only_logistic": "Time only logistic",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "calibrated_logistic": "Calibrated logistic",
    "unweighted_logistic": "Logistic without class weights",
    "hardware_rule": "Legs or grid fins rule",
}

# Simple references that a learned model has to beat.
BASELINE_LABELS = frozenset(
    MODEL_LABELS[name] for name in ("historical_rate", "time_only_logistic", "hardware_rule")
)


def _to_float(values):
    return values.astype(float)


def build_preprocessor(features: FeatureSpec) -> ColumnTransformer:
    """Build typed preprocessing for one feature specification."""
    transformers = []
    if features.numeric:
        numeric = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric, list(features.numeric)))
    if features.boolean:
        boolean = Pipeline(
            [
                ("to_float", FunctionTransformer(_to_float, feature_names_out="one-to-one")),
                ("impute", SimpleImputer(strategy="most_frequent")),
            ]
        )
        transformers.append(("boolean", boolean, list(features.boolean)))
    if features.categorical:
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical, list(features.categorical)))
    return ColumnTransformer(transformers=transformers, sparse_threshold=0)


def build_model(model_name: str, features: FeatureSpec = DEPLOYMENT_FEATURES) -> BaseEstimator:
    """Construct a deliberately small set of contrasting estimators."""
    if model_name == "time_only_logistic":
        features = TIME_ONLY
        model_name = "logistic_regression"

    preprocessor = build_preprocessor(features)
    if model_name in {"logistic_regression", "calibrated_logistic", "unweighted_logistic"}:
        classifier: BaseEstimator = LogisticRegression(
            max_iter=2000,
            class_weight=None if model_name == "unweighted_logistic" else "balanced",
            random_state=42,
        )
    elif model_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    elif model_name == "gradient_boosting":
        classifier = GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.04,
            max_depth=2,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    pipeline = Pipeline([("preprocess", preprocessor), ("classifier", classifier)])
    if model_name == "calibrated_logistic":
        return CalibratedClassifierCV(
            estimator=pipeline,
            method="sigmoid",
            cv=TimeSeriesSplit(n_splits=3),
        )
    return pipeline


def expanding_windows(
    rows: int, initial_train_size: int = 40, test_size: int = 10
) -> list[tuple[int, int]]:
    """Return expanding train boundaries followed by fixed test windows."""
    if initial_train_size < 20 or test_size < 5:
        raise ValueError("Temporal windows are too small for this study")
    windows = []
    train_stop = initial_train_size
    while train_stop < rows:
        test_stop = min(train_stop + test_size, rows)
        if test_stop - train_stop < 5:
            break
        windows.append((train_stop, test_stop))
        train_stop = test_stop
    if not windows:
        raise ValueError("No temporal evaluation windows can be created")
    return windows


def _safe_roc_auc(actual: pd.Series, probability: np.ndarray) -> float:
    return float(roc_auc_score(actual, probability)) if actual.nunique() == 2 else float("nan")


def _metric_row(actual: pd.Series, predicted: np.ndarray, probability: np.ndarray) -> dict:
    return {
        "Accuracy": float(accuracy_score(actual, predicted)),
        "BalancedAccuracy": (
            float(balanced_accuracy_score(actual, predicted))
            if actual.nunique() == 2
            else float("nan")
        ),
        "ROCAUC": _safe_roc_auc(actual, probability),
        "Brier": float(brier_score_loss(actual, probability)),
        "LogLoss": float(log_loss(actual, probability, labels=[0, 1])),
        "Precision": float(precision_score(actual, predicted, zero_division=0)),
        "Recall": float(recall_score(actual, predicted, zero_division=0)),
        "F1": float(f1_score(actual, predicted, zero_division=0)),
    }


def _has_landing_hardware(data: pd.DataFrame) -> pd.Series:
    return data["Legs"].astype(bool) | data["GridFins"].astype(bool)


def hardware_rule_probability(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Return the past landing rate of boosters with, or without, legs or grid fins.

    Boosters with neither were almost never meant to land, so at the 50% line this is the rule
    "it lands if it has legs or grid fins".
    """
    rates = train["Class"].groupby(_has_landing_hardware(train)).mean()
    probability = _has_landing_hardware(test).map(rates).astype(float)
    return probability.fillna(float(train["Class"].mean())).to_numpy()


def backtest_model(
    data: pd.DataFrame,
    model_name: str,
    features: FeatureSpec = DEPLOYMENT_FEATURES,
    attempted_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate one model through expanding temporal windows.

    With ``attempted_only`` the windows keep the same flight numbers, but launches without a
    landing attempt are removed from both training and testing.
    """
    ordered = data.sort_values("FlightNumber").reset_index(drop=True)
    predictions = []
    fold_metrics = []
    for fold_number, (train_stop, test_stop) in enumerate(expanding_windows(len(ordered)), 1):
        train = ordered.iloc[:train_stop]
        test = ordered.iloc[train_stop:test_stop]
        if attempted_only:
            train = train.loc[landing_attempted(train["Outcome"])]
            test = test.loc[landing_attempted(test["Outcome"])]
        if model_name == "historical_rate":
            probability = np.repeat(float(train["Class"].mean()), len(test))
        elif model_name == "hardware_rule":
            probability = hardware_rule_probability(train, test)
        else:
            estimator = build_model(model_name, features)
            estimator.fit(train[features.columns], train["Class"])
            probability = estimator.predict_proba(test[features.columns])[:, 1]
        predicted = (probability >= 0.5).astype(int)
        metrics = _metric_row(test["Class"], predicted, probability)
        metrics.update(
            {
                "Model": MODEL_LABELS.get(model_name, model_name),
                "Fold": fold_number,
                "TrainEnd": int(train["FlightNumber"].max()),
                "TestStart": int(test["FlightNumber"].min()),
                "TestEnd": int(test["FlightNumber"].max()),
                "TestSamples": len(test),
            }
        )
        fold_metrics.append(metrics)
        for row_index, (_, row) in enumerate(test.iterrows()):
            predictions.append(
                {
                    "Model": MODEL_LABELS.get(model_name, model_name),
                    "Fold": fold_number,
                    "FlightNumber": int(row["FlightNumber"]),
                    "Actual": int(row["Class"]),
                    "Predicted": int(predicted[row_index]),
                    "Probability": float(probability[row_index]),
                }
            )
    return pd.DataFrame(fold_metrics), pd.DataFrame(predictions)


def bootstrap_interval(
    predictions: pd.DataFrame,
    metric: Callable[[pd.Series, pd.Series], float] = balanced_accuracy_score,
    iterations: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return a percentile bootstrap interval over out of period predictions."""
    generator = np.random.default_rng(seed)
    values = []
    for _ in range(iterations):
        indices = generator.integers(0, len(predictions), len(predictions))
        sample = predictions.iloc[indices]
        if sample["Actual"].nunique() < 2:
            continue
        values.append(metric(sample["Actual"], sample["Predicted"]))
    if not values:
        return float("nan"), float("nan")
    return tuple(float(value) for value in np.percentile(values, [2.5, 97.5]))


def summarize_backtest(folds: pd.DataFrame, predictions: pd.DataFrame) -> dict:
    """Aggregate all out of period predictions and fold variation."""
    metrics = _metric_row(
        predictions["Actual"],
        predictions["Predicted"].to_numpy(),
        predictions["Probability"].to_numpy(),
    )
    interval_low, interval_high = bootstrap_interval(predictions)
    valid_folds = folds["BalancedAccuracy"].dropna()
    return {
        "Model": predictions["Model"].iloc[0],
        **metrics,
        "BalancedAccuracyMean": float(valid_folds.mean()),
        "BalancedAccuracyStd": float(valid_folds.std(ddof=0)),
        "BalancedAccuracyCILow": interval_low,
        "BalancedAccuracyCIHigh": interval_high,
        "ROCAUCMean": float(folds["ROCAUC"].dropna().mean()),
        "Folds": int(folds["Fold"].nunique()),
        "EvaluationSamples": len(predictions),
    }


def run_model_comparison(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare baseline, linear, and tree models on identical windows."""
    summaries = []
    all_folds = []
    all_predictions = []
    for model_name in (
        "historical_rate",
        "time_only_logistic",
        "hardware_rule",
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    ):
        features = TIME_ONLY if model_name == "time_only_logistic" else DEPLOYMENT_FEATURES
        folds, predictions = backtest_model(data, model_name, features)
        summaries.append(summarize_backtest(folds, predictions))
        all_folds.append(folds)
        all_predictions.append(predictions)
    comparison = pd.DataFrame(summaries).sort_values(
        "BalancedAccuracy", ascending=False, kind="stable"
    )
    return comparison.reset_index(drop=True), pd.concat(all_folds), pd.concat(all_predictions)


def model_row(table: pd.DataFrame, label: str) -> pd.Series:
    """Return the row of one model from a results table."""
    return table.loc[table["Model"] == label].iloc[0]


def best_learned_model(comparison: pd.DataFrame) -> pd.Series:
    """Return the best scoring row that is not one of the simple references."""
    learned = comparison.loc[~comparison["Model"].isin(BASELINE_LABELS)]
    return learned.sort_values("BalancedAccuracy", ascending=False, kind="stable").iloc[0]


def better_or_worse(before: float, after: float) -> str:
    """Compare two error scores at three decimals. Lower is better."""
    if round(after, 3) == round(before, 3):
        return "unchanged"
    return "better" if after < before else "worse"


def run_ablation_study(data: pd.DataFrame) -> pd.DataFrame:
    """Measure how feature groups affect temporal logistic performance."""
    rows = []
    for label, features in ABLATION_FEATURES.items():
        folds, predictions = backtest_model(data, "logistic_regression", features)
        summary = summarize_backtest(folds, predictions)
        summary["FeatureSet"] = label
        rows.append(summary)
    return (
        pd.DataFrame(rows).sort_values("BalancedAccuracy", ascending=False).reset_index(drop=True)
    )


def run_calibration_study(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare raw, sigmoid calibrated, and unweighted logistic probabilities."""
    summaries = []
    predictions = []
    for model_name in ("logistic_regression", "calibrated_logistic", "unweighted_logistic"):
        folds, model_predictions = backtest_model(data, model_name, DEPLOYMENT_FEATURES)
        summaries.append(summarize_backtest(folds, model_predictions))
        predictions.append(model_predictions)
    return pd.DataFrame(summaries), pd.concat(predictions).reset_index(drop=True)


def failure_detection(data: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Count which kinds of missed landings each model flags out of period."""
    groups = data.set_index("FlightNumber")["Outcome"].pipe(outcome_group)
    joined = predictions.assign(OutcomeGroup=predictions["FlightNumber"].map(groups))
    joined["Flagged"] = joined["Predicted"].eq(0)
    rows = []
    for model_name, group in joined.groupby("Model", sort=False):
        counts = group.groupby("OutcomeGroup")["Flagged"].agg(["sum", "count"])
        counts = counts.reindex([FAILED, NO_ATTEMPT, LANDED], fill_value=0)
        rows.append(
            {
                "Model": model_name,
                "FailedLandingsFlagged": int(counts.loc[FAILED, "sum"]),
                "FailedLandings": int(counts.loc[FAILED, "count"]),
                "NoAttemptFlagged": int(counts.loc[NO_ATTEMPT, "sum"]),
                "NoAttempt": int(counts.loc[NO_ATTEMPT, "count"]),
                "LandingsDoubted": int(counts.loc[LANDED, "sum"]),
                "Landings": int(counts.loc[LANDED, "count"]),
            }
        )
    return pd.DataFrame(rows)


def run_attempted_study(data: pd.DataFrame) -> pd.DataFrame:
    """Repeat the backtest on launches that tried to land.

    This asks the harder question, whether an attempted landing works. The main study mostly
    measures whether a landing was planned.
    """
    rows = []
    for model_name in ("historical_rate", "logistic_regression", "random_forest"):
        folds, predictions = backtest_model(data, model_name, attempted_only=True)
        failed = predictions["Actual"].eq(0)
        flagged = predictions["Predicted"].eq(0)
        summary = summarize_backtest(folds, predictions)
        summary["Failures"] = int(failed.sum())
        summary["FailuresCaught"] = int((failed & flagged).sum())
        summary["LandingsDoubted"] = int((~failed & flagged).sum())
        rows.append(summary)
    return pd.DataFrame(rows)


def run_split_comparison(
    data: pd.DataFrame,
    shuffles: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Score the same models with shuffled folds and with expanding windows.

    Shuffled folds are scored twice: on every launch, and only on the launches that the expanding
    windows test. The first step shows what easier test flights are worth, and the second shows
    what training on later flights is worth.
    """
    ordered = data.sort_values("FlightNumber").reset_index(drop=True)
    actual = ordered["Class"]
    first_test_row = expanding_windows(len(ordered))[0][0]
    rows = []
    for model_name, repeats in (
        shuffles or {"logistic_regression": 40, "random_forest": 10}
    ).items():
        every_launch, late_launches = [], []
        for seed in range(repeats):
            predicted = np.zeros(len(ordered), dtype=int)
            folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for train_rows, test_rows in folds.split(ordered, actual):
                model = build_model(model_name, DEPLOYMENT_FEATURES)
                model.fit(
                    ordered.iloc[train_rows][DEPLOYMENT_FEATURES.columns], actual.iloc[train_rows]
                )
                predicted[test_rows] = model.predict(
                    ordered.iloc[test_rows][DEPLOYMENT_FEATURES.columns]
                )
            every_launch.append(balanced_accuracy_score(actual, predicted))
            late_launches.append(
                balanced_accuracy_score(actual[first_test_row:], predicted[first_test_row:])
            )
        _folds, predictions = backtest_model(data, model_name)
        in_time_order = balanced_accuracy_score(predictions["Actual"], predictions["Predicted"])
        for training, scored_on, scores in (
            ("Shuffled", "All launches", every_launch),
            ("Shuffled", "Test window launches", late_launches),
            ("Time order", "Test window launches", [in_time_order]),
        ):
            rows.append(
                {
                    "Model": MODEL_LABELS[model_name],
                    "Training": training,
                    "ScoredOn": scored_on,
                    "BalancedAccuracy": float(np.mean(scores)),
                    "Lowest": float(np.min(scores)),
                    "Highest": float(np.max(scores)),
                    "Runs": len(scores),
                }
            )
    return pd.DataFrame(rows)


def calibration_table(predictions: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """Return observed versus predicted rates for each model."""
    rows = []
    for model_name, group in predictions.groupby("Model"):
        observed, predicted = calibration_curve(
            group["Actual"], group["Probability"], n_bins=bins, strategy="quantile"
        )
        for bin_number, (mean_prediction, observed_rate) in enumerate(
            zip(predicted, observed, strict=True), 1
        ):
            rows.append(
                {
                    "Model": model_name,
                    "Bin": bin_number,
                    "MeanPredicted": float(mean_prediction),
                    "ObservedRate": float(observed_rate),
                }
            )
    return pd.DataFrame(rows)


def run_experiments(data: pd.DataFrame) -> ExperimentResults:
    """Run the complete reproducible experiment suite."""
    comparison, folds, predictions = run_model_comparison(data)
    ablations = run_ablation_study(data)
    calibration, calibration_predictions = run_calibration_study(data)
    return ExperimentResults(
        comparison=comparison,
        folds=folds,
        predictions=predictions,
        ablations=ablations,
        calibration=calibration,
        calibration_predictions=calibration_predictions,
        importance=feature_importance(data),
        detection=failure_detection(
            data,
            pd.concat(
                [
                    predictions,
                    calibration_predictions.loc[
                        ~calibration_predictions["Model"].isin(predictions["Model"])
                    ],
                ]
            ),
        ),
        attempted=run_attempted_study(data),
    )


def error_analysis(data: pd.DataFrame, predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    """Join mistakes to mission context for qualitative review."""
    selected = predictions.loc[predictions["Model"] == model]
    errors = selected.loc[selected["Actual"] != selected["Predicted"]]
    columns = [
        "FlightNumber",
        "Date",
        "PayloadMass",
        "Orbit",
        "LaunchSite",
        "Flights",
        "Reused",
        "OutcomeGroup",
        "Actual",
        "Predicted",
        "Probability",
    ]
    data = data.assign(OutcomeGroup=outcome_group(data["Outcome"]))
    return errors.merge(data, on="FlightNumber", how="left", suffixes=("", "_Source"))[columns]


def feature_importance(data: pd.DataFrame, repeats: int = 40, seed: int = 42) -> pd.DataFrame:
    """Measure how much shuffling each input costs across all expanding windows.

    A single window holds at most three misses, so the shuffled predictions of every window are
    pooled before they are scored, as in the main comparison.
    """
    ordered = data.sort_values("FlightNumber").reset_index(drop=True)
    columns = DEPLOYMENT_FEATURES.columns
    generator = np.random.default_rng(seed)
    windows = []
    for train_stop, test_stop in expanding_windows(len(ordered)):
        train = ordered.iloc[:train_stop]
        model = build_model("logistic_regression", DEPLOYMENT_FEATURES)
        model.fit(train[columns], train["Class"])
        windows.append((model, ordered.iloc[train_stop:test_stop]))
    actual = np.concatenate([test["Class"].to_numpy() for _model, test in windows])
    reference = balanced_accuracy_score(
        actual, np.concatenate([model.predict(test[columns]) for model, test in windows])
    )
    rows = []
    for column in columns:
        shuffled_predictions = []
        for model, test in windows:
            shuffled = pd.concat([test[columns]] * repeats, ignore_index=True)
            shuffled[column] = np.concatenate(
                [generator.permutation(test[column].to_numpy()) for _ in range(repeats)]
            )
            shuffled_predictions.append(model.predict(shuffled).reshape(repeats, len(test)))
        drops = [
            reference - balanced_accuracy_score(actual, predicted)
            for predicted in np.concatenate(shuffled_predictions, axis=1)
        ]
        rows.append(
            {
                "Feature": column,
                "Importance": float(np.mean(drops)),
                "ImportanceStd": float(np.std(drops)),
            }
        )
    return pd.DataFrame(rows).sort_values("Importance", ascending=False, kind="stable")


def logistic_coefficients(data: pd.DataFrame) -> pd.DataFrame:
    """Return fitted coefficient direction and magnitude for interpretation."""
    model = build_model("logistic_regression", DEPLOYMENT_FEATURES)
    model.fit(data[DEPLOYMENT_FEATURES.columns], data["Class"])
    preprocessor = model.named_steps["preprocess"]
    classifier = model.named_steps["classifier"]
    names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    coefficients = classifier.coef_[0]
    return pd.DataFrame(
        {
            "Feature": names,
            "Coefficient": coefficients,
            "AbsoluteCoefficient": np.abs(coefficients),
        }
    ).sort_values("AbsoluteCoefficient", ascending=False)
