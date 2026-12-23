"""Generate reproducible experiment tables, diagnostics, and the model card."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px

from spacex_falcon.analytics import modeling_frame
from spacex_falcon.data import load_launch_data
from spacex_falcon.evaluation import (
    ExperimentResults,
    best_learned_model,
    better_or_worse,
    calibration_table,
    error_analysis,
    logistic_coefficients,
    model_row,
    run_experiments,
    run_split_comparison,
)
from spacex_falcon.outcomes import FAILED, LOST_EARLIER, NO_ATTEMPT, outcome_breakdown
from spacex_falcon.saved import save_experiments

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def markdown_table(data: pd.DataFrame, columns: list[str]) -> str:
    """Render a compact Markdown table without optional dependencies."""
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(str(row[column]) for column in columns) + " |"
        for _, row in data[columns].iterrows()
    ]
    return "\n".join([header, separator, *rows])


def rounded(data: pd.DataFrame, columns: list[str]) -> str:
    """Render selected columns with three decimals."""
    table = data[columns].copy()
    for column in table.select_dtypes("float"):
        table[column] = table[column].map("{:.3f}".format)
    return markdown_table(table, columns)


def model_card(results: ExperimentResults, outcomes: pd.DataFrame, splits: pd.DataFrame) -> str:
    """Create an evidence based model card from generated metrics."""
    best = best_learned_model(results.comparison)
    rule = model_row(results.comparison, "Legs or grid fins rule")
    baseline = model_row(results.comparison, "Historical rate baseline")
    raw = model_row(results.calibration, "Logistic regression")
    calibrated = model_row(results.calibration, "Calibrated logistic")
    unweighted = model_row(results.calibration, "Logistic without class weights")
    group_counts = outcomes.groupby("OutcomeGroup")["Launches"].sum()
    misses = int(outcomes.loc[outcomes["Class"] == 0, "Launches"].sum())
    launches = int(outcomes["Launches"].sum())
    interval = f"[{rule['BalancedAccuracyCILow']:.3f}, {rule['BalancedAccuracyCIHigh']:.3f}]"
    best_interval = f"[{best['BalancedAccuracyCILow']:.3f}, {best['BalancedAccuracyCIHigh']:.3f}]"
    metrics = [
        "Model",
        "BalancedAccuracy",
        "BalancedAccuracyCILow",
        "BalancedAccuracyCIHigh",
        "BalancedAccuracyMean",
        "ROCAUC",
        "ROCAUCMean",
        "Brier",
        "LogLoss",
        "F1",
    ]
    return f"""# Model card

## Intended use

This study asks how well the recorded Falcon 9 landing label can be predicted from information
available before launch. It is an educational retrospective analysis, not an operational SpaceX
system.

## What is predicted

The course label is 1 when the booster came down under control and 0 for everything else. Of the
{misses} zeros among {launches} launches, {group_counts[NO_ATTEMPT]} boosters never tried to land,
{group_counts[LOST_EARLIER]} were lost before landing, and {group_counts[FAILED]} tried and failed.
The label therefore mixes "not meant to land" with "failed to land".

{markdown_table(outcomes, ["Class", "OutcomeGroup", "Outcome", "Launches"])}

## Evaluation design

All results use five expanding windows. The first model trains on flights 1 through 40 and tests
on 41 through 50. The training history then expands by ten flights until the final test window,
flights 81 through 90. Preprocessing is fitted independently inside every training window.

`BalancedAccuracy` and `ROCAUC` pool all 50 test predictions. The columns that end in `Mean`
average the four windows that contain both outcomes. The pooled ROC AUC also compares launches
from different windows, which is why the historical rate baseline does not get 0.5 there although
it gives every launch in a window the same probability.

## Results

{rounded(results.comparison, metrics)}

The best learned model is **{best["Model"]}** with balanced accuracy
**{best["BalancedAccuracy"]:.3f}** {best_interval}, against
**{baseline["BalancedAccuracy"]:.3f}** for the historical rate. The rule "it lands if it has legs
or grid fins" scores **{rule["BalancedAccuracy"]:.3f}** {interval} without any other input. The
test windows hold only 11 zeros, so one more correct zero is worth 0.045. The gaps between
the rule, the random forest and logistic regression are about that size, and the order of the two
learned models flips when windows are averaged instead of pooled. This study does not name a
winner.

## What the models catch

{markdown_table(results.detection, list(results.detection.columns))}

The models find some boosters that were not meant to land. None of the compared models flags a
landing that then failed. The calibrated logistic model does flag two, but only because it puts
seven of the ten launches in window 71 to 80 just below 50%, and four of those landed.

Repeating the backtest on attempted landings only, with the same windows, gives:

{
        rounded(
            results.attempted,
            [
                "Model",
                "EvaluationSamples",
                "Failures",
                "FailuresCaught",
                "LandingsDoubted",
                "BalancedAccuracy",
            ],
        )
    }

## Input groups

{rounded(results.ablations, ["FeatureSet", "BalancedAccuracy", "BalancedAccuracyMean", "Brier"])}

Almost all of the signal comes from legs and grid fins. The time only model predicts a landing
for every test launch, so its 0.500 does not show that the era is unimportant. `ReusedCount` is
not used, because the source recorded it after the last launch and it gives away the outcome.

## Shuffled folds against time order

{
        rounded(
            splits,
            ["Model", "Training", "ScoredOn", "BalancedAccuracy", "Lowest", "Highest", "Runs"],
        )
    }

Shuffled folds look better mostly because they also score the early launches, which are easier.
Scored on the same 50 launches, the remaining gap is small compared with the intervals above.

## Calibration

Sigmoid calibration changed the Brier score from **{raw["Brier"]:.3f}** to
**{calibrated["Brier"]:.3f}** ({
        better_or_worse(raw["Brier"], calibrated["Brier"])
    }) and the log loss from
**{raw["LogLoss"]:.3f}** to **{calibrated["LogLoss"]:.3f}**
({
        better_or_worse(raw["LogLoss"], calibrated["LogLoss"])
    }). The application keeps the uncalibrated model.

That model uses balanced class weights, which shift its probabilities. Without them the same model
scores **{unweighted["BalancedAccuracy"]:.3f}** balanced accuracy and a Brier score of
**{unweighted["Brier"]:.3f}**. The difference is small and was seen only after testing.

## Important limitations

1. The dataset contains only 90 launches and ends in November 2020.
2. The label mixes boosters that were not meant to land with landings that failed.
3. The landing rate rises over time, so the training and test launches differ.
4. The final ten launches are all landings, so balanced accuracy and ROC AUC are not defined in
   that window.
5. Launch site, booster hardware, and period are confounded. No coefficient or importance is a
   cause.
6. The bootstrap intervals resample the 50 test predictions. They do not refit the models, and
   they treat launches of the same booster as independent.

More about the data is in `docs/DATA_NOTES.md`.

## Reproduction

Run `python scripts/generate_report.py` after installing the project with `requirements.lock`.
Generated CSV files and interactive figures are written beneath `reports/`.
"""


def main() -> None:
    """Run every experiment and write reviewable artifacts."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = modeling_frame(load_launch_data())
    results = run_experiments(data)
    outcomes = outcome_breakdown(data)
    splits = run_split_comparison(data)

    save_experiments(results, data, REPORTS)
    extra_tables = {
        "logistic_coefficients.csv": logistic_coefficients(data),
        "outcome_breakdown.csv": outcomes,
        "prediction_errors.csv": error_analysis(data, results.predictions, "Logistic regression"),
        "split_comparison.csv": splits,
    }
    for file_name, table in extra_tables.items():
        table.to_csv(REPORTS / file_name, index=False, float_format="%.12g")
    (REPORTS / "model_card.md").write_text(model_card(results, outcomes, splits), encoding="utf-8")

    comparison_figure = px.bar(
        results.comparison,
        x="Model",
        y="BalancedAccuracy",
        title="Expanding window model comparison",
    )
    comparison_figure.write_html(
        FIGURES / "model_comparison.html",
        include_plotlyjs="cdn",
        div_id="model-comparison-figure",
    )
    calibration_figure = px.line(
        calibration_table(results.calibration_predictions),
        x="MeanPredicted",
        y="ObservedRate",
        color="Model",
        markers=True,
        title="Temporal calibration",
    )
    calibration_figure.write_html(
        FIGURES / "calibration.html",
        include_plotlyjs="cdn",
        div_id="calibration-figure",
    )
    ablation_figure = px.bar(
        results.ablations,
        x="FeatureSet",
        y="BalancedAccuracy",
        title="Feature ablation",
    )
    ablation_figure.write_html(
        FIGURES / "ablation.html",
        include_plotlyjs="cdn",
        div_id="ablation-figure",
    )


if __name__ == "__main__":
    main()
