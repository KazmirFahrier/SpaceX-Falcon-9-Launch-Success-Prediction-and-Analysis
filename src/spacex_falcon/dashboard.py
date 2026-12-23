"""Interactive historical analysis, inference, and model diagnostics."""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html

from spacex_falcon.analytics import (
    modeling_frame,
    site_success,
    yearly_outcomes,
    yearly_success,
)
from spacex_falcon.data import load_launch_data, validate_launch_data
from spacex_falcon.evaluation import (
    BASELINE_LABELS,
    ExperimentResults,
    best_learned_model,
    better_or_worse,
    calibration_table,
    error_analysis,
    model_row,
    run_experiments,
)
from spacex_falcon.model import (
    extrapolation_warnings,
    input_problems,
    prediction_record,
    train_temporal_model,
)
from spacex_falcon.outcomes import (
    FAILED,
    LANDED,
    LOST_EARLIER,
    NO_ATTEMPT,
    OUTCOME_GROUPS,
    outcome_group,
)
from spacex_falcon.saved import load_saved_experiments

OUTCOME_COLORS = {
    LANDED: "#257de0",
    FAILED: "#f47230",
    NO_ATTEMPT: "#00b894",
    LOST_EARLIER: "#f2a600",
}


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _comparison_table(comparison: pd.DataFrame) -> list[dict]:
    rows = []
    for _, row in comparison.iterrows():
        rows.append(
            {
                "Model": row["Model"],
                "Balanced accuracy": _percent(row["BalancedAccuracy"]),
                "95% interval": (
                    f"{_percent(row['BalancedAccuracyCILow'])} to "
                    f"{_percent(row['BalancedAccuracyCIHigh'])}"
                ),
                "Average of windows": _percent(row["BalancedAccuracyMean"]),
                "ROC AUC": f"{row['ROCAUC']:.3f}",
                "Brier": f"{row['Brier']:.3f}",
                "Log loss": f"{row['LogLoss']:.3f}",
                "F1": _percent(row["F1"]),
            }
        )
    return rows


def _detection_table(detection: pd.DataFrame) -> list[dict]:
    return [
        {
            "Model": row["Model"],
            "Real landing failures flagged": f"{row['FailedLandingsFlagged']} of "
            f"{row['FailedLandings']}",
            "No landing attempt flagged": f"{row['NoAttemptFlagged']} of {row['NoAttempt']}",
            "Good landings doubted": f"{row['LandingsDoubted']} of {row['Landings']}",
        }
        for _, row in detection.iterrows()
    ]


def _html_table(records: list[dict], table_id: str, limit: int | None = None):
    """Render a dependency free responsive HTML table."""
    visible = records[:limit] if limit else records
    columns = list(visible[0]) if visible else []
    return html.Div(
        html.Table(
            [
                html.Thead(html.Tr([html.Th(column) for column in columns])),
                html.Tbody(
                    [
                        html.Tr([html.Td(record.get(column, "")) for column in columns])
                        for record in visible
                    ]
                ),
            ],
            id=table_id,
            style={"width": "100%", "borderCollapse": "collapse"},
        ),
        style={"overflowX": "auto"},
    )


def _diagnostic_figures(
    data: pd.DataFrame, experiments: ExperimentResults
) -> tuple[go.Figure, go.Figure, go.Figure, go.Figure, go.Figure, pd.DataFrame]:
    comparison = experiments.comparison.copy()
    comparison["ErrorPlus"] = comparison["BalancedAccuracyCIHigh"] - comparison["BalancedAccuracy"]
    comparison["ErrorMinus"] = comparison["BalancedAccuracy"] - comparison["BalancedAccuracyCILow"]
    comparison["Kind"] = [
        "Simple reference" if model in BASELINE_LABELS else "Learned model"
        for model in comparison["Model"]
    ]
    model_figure = px.bar(
        comparison,
        x="Model",
        y="BalancedAccuracy",
        color="Kind",
        error_y="ErrorPlus",
        error_y_minus="ErrorMinus",
        category_orders={
            "Model": list(comparison["Model"]),
            "Kind": ["Learned model", "Simple reference"],
        },
        color_discrete_map={"Learned model": "#257de0", "Simple reference": "#9aa5b5"},
        title="Out of period balanced accuracy with bootstrap intervals",
        labels={"BalancedAccuracy": "Balanced accuracy", "Kind": ""},
    )
    model_figure.update_xaxes(title=None)
    model_figure.update_yaxes(range=[0, 1], tickformat=".0%")

    fold_figure = px.line(
        experiments.folds,
        x="TestEnd",
        y="BalancedAccuracy",
        color="Model",
        markers=True,
        title="Performance through expanding temporal windows",
        labels={"TestEnd": "Final flight in test window", "BalancedAccuracy": "Balanced accuracy"},
    )
    fold_figure.update_yaxes(range=[0, 1], tickformat=".0%")

    calibration = calibration_table(experiments.calibration_predictions)
    calibration_figure = px.line(
        calibration,
        x="MeanPredicted",
        y="ObservedRate",
        color="Model",
        markers=True,
        title="Probability calibration across temporal predictions",
        labels={"MeanPredicted": "Mean predicted probability", "ObservedRate": "Observed rate"},
    )
    calibration_figure.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line_dash="dash")
    )
    calibration_figure.update_xaxes(range=[0, 1], tickformat=".0%")
    calibration_figure.update_yaxes(range=[0, 1], tickformat=".0%")

    ablation_figure = px.bar(
        experiments.ablations,
        x="FeatureSet",
        y="BalancedAccuracy",
        title="Feature ablation under temporal validation",
        labels={"FeatureSet": "Feature set", "BalancedAccuracy": "Balanced accuracy"},
    )
    ablation_figure.update_yaxes(range=[0, 1], tickformat=".0%")

    importance_figure = px.bar(
        experiments.importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        error_x="ImportanceStd",
        title="Drop in balanced accuracy when one input is shuffled, all five windows",
    )
    errors = error_analysis(data, experiments.predictions, "Logistic regression")
    errors = errors.copy()
    errors["Date"] = errors["Date"].astype(str)
    errors["Probability"] = errors["Probability"].round(3)
    errors["PayloadMass"] = errors["PayloadMass"].round().astype(int)
    errors["Reused"] = errors["Reused"].map({True: "Yes", False: "No"})
    return model_figure, fold_figure, calibration_figure, ablation_figure, importance_figure, errors


def create_app(
    data: pd.DataFrame | None = None,
    experiment_results: ExperimentResults | None = None,
) -> Dash:
    """Create a fully initialized analytical Dash application.

    Experiments come from the saved reports when those match the data and the code. Otherwise they
    are run again, which takes under a minute.
    """
    validated = load_launch_data() if data is None else validate_launch_data(data)
    launch_data = modeling_frame(validated)
    experiments = (
        experiment_results or load_saved_experiments(launch_data) or run_experiments(launch_data)
    )
    model, report = train_temporal_model(launch_data)

    sites = sorted(launch_data["LaunchSite"].dropna().unique())
    orbits = sorted(launch_data["Orbit"].dropna().unique())
    min_payload = int(launch_data["PayloadMass"].min())
    max_payload = int(launch_data["PayloadMass"].max())
    next_flight = int(launch_data["FlightNumber"].max()) + 1
    comparison_rows = _comparison_table(experiments.comparison)
    best = best_learned_model(experiments.comparison)
    rule = model_row(experiments.comparison, "Legs or grid fins rule")
    historical_rate = model_row(experiments.comparison, "Historical rate baseline")
    raw_calibration = model_row(experiments.calibration, "Logistic regression")
    sigmoid_calibration = model_row(experiments.calibration, "Calibrated logistic")
    brier_change = (raw_calibration["Brier"], sigmoid_calibration["Brier"])
    log_loss_change = (raw_calibration["LogLoss"], sigmoid_calibration["LogLoss"])
    groups = outcome_group(launch_data["Outcome"])
    group_counts = groups.value_counts().reindex(OUTCOME_GROUPS, fill_value=0)
    key_finding_text = (
        f"Over five expanding windows the best learned model, {best['Model'].lower()}, reaches "
        f"{_percent(best['BalancedAccuracy'])} balanced accuracy. One rule, that a booster lands "
        f"if it carries legs or grid fins, reaches {_percent(rule['BalancedAccuracy'])}, and the "
        f"historical rate reaches {_percent(historical_rate['BalancedAccuracy'])}. The intervals "
        "of the model and the rule overlap widely, so the sample cannot say which is better."
    )
    label_text = (
        f"The course label counts {len(groups) - group_counts[LANDED]} of {len(groups)} launches "
        f"as unsuccessful. Of these, {group_counts[NO_ATTEMPT]} never tried to land, "
        f"{group_counts[LOST_EARLIER]} were lost before landing, and {group_counts[FAILED]} tried "
        "and failed. The models therefore learn mostly which launches were meant to land. The "
        "table counts what each one flagged in the test windows."
    )
    logistic = model_row(experiments.comparison, "Logistic regression")
    report_text = (
        "The estimate comes from logistic regression. In the backtest it had a ROC AUC of "
        f"{logistic['ROCAUCMean']:.3f} on average within a window, a Brier score of "
        f"{report.brier:.3f}, and "
        f"balanced accuracy {_percent(report.balanced_accuracy)} with a 95% bootstrap interval "
        f"from {_percent(report.balanced_accuracy_ci_low)} to "
        f"{_percent(report.balanced_accuracy_ci_high)}."
    )
    (
        model_figure,
        fold_figure,
        calibration_figure,
        ablation_figure,
        importance_figure,
        errors,
    ) = _diagnostic_figures(launch_data, experiments)

    annual = yearly_success(validated)
    annual_figure = px.line(
        annual,
        x="LaunchYear",
        y="SuccessRate",
        markers=True,
        title="Landing rate by year, with launches that never tried to land counted as zero",
        labels={"LaunchYear": "Launch year", "SuccessRate": "Landing success rate"},
    )
    annual_figure.update_yaxes(range=[0, 1], tickformat=".0%")

    outcome_figure = px.bar(
        yearly_outcomes(validated),
        x="LaunchYear",
        y="Launches",
        color="OutcomeGroup",
        category_orders={"OutcomeGroup": list(OUTCOME_GROUPS)},
        color_discrete_map=OUTCOME_COLORS,
        title="What happened to the booster, by year",
        labels={"LaunchYear": "Launch year", "OutcomeGroup": "Outcome"},
    )
    outcome_figure.update_traces(marker_line={"color": "white", "width": 2})

    site_summary = site_success(validated)
    site_figure = px.bar(
        site_summary,
        x="LaunchSite",
        y="SuccessRate",
        hover_data=["Launches"],
        title="Site outcomes reflect both location and historical era",
        labels={"LaunchSite": "Launch site", "SuccessRate": "Landing success rate"},
    )
    site_figure.update_yaxes(range=[0, 1], tickformat=".0%")

    app = Dash(__name__)
    app.title = "Falcon 9 Temporal Generalization"
    app.layout = html.Main(
        [
            html.H1("Falcon 9 Landing Success: Temporal Generalization"),
            html.P(
                "How well can landing success be predicted from information available before "
                "launch, and how does performance change as the program matures?"
            ),
            dcc.Tabs(
                [
                    dcc.Tab(
                        label="Overview",
                        children=[
                            html.Section(
                                [
                                    html.H2("Key finding"),
                                    html.P(key_finding_text),
                                ]
                            ),
                            _html_table(comparison_rows, "model-results-table"),
                            html.Section(
                                [
                                    html.H2("What the label measures"),
                                    html.P(label_text),
                                    _html_table(
                                        _detection_table(experiments.detection),
                                        "failure-detection-table",
                                    ),
                                ]
                            ),
                            html.Section(
                                [
                                    html.H2("Explicit landing probability"),
                                    html.P(report_text),
                                    html.Label(
                                        f"Launch number in this dataset (the next one is "
                                        f"{next_flight})",
                                        htmlFor="prediction-flight",
                                    ),
                                    dcc.Input(
                                        id="prediction-flight",
                                        type="number",
                                        min=1,
                                        step=1,
                                        value=next_flight,
                                    ),
                                    html.Label(
                                        "Payload mass in kilograms", htmlFor="prediction-payload"
                                    ),
                                    dcc.Input(
                                        id="prediction-payload",
                                        type="number",
                                        min=0,
                                        step="any",
                                        value=int(launch_data["PayloadMass"].median()),
                                    ),
                                    html.Label(
                                        "Booster flight count, including this launch "
                                        "(1 is a new booster, more is a reused one)",
                                        htmlFor="prediction-booster-flights",
                                    ),
                                    dcc.Input(
                                        id="prediction-booster-flights",
                                        type="number",
                                        min=1,
                                        step=1,
                                        value=1,
                                    ),
                                    html.Label("Launch site", htmlFor="prediction-site"),
                                    dcc.Dropdown(
                                        id="prediction-site",
                                        options=[{"label": site, "value": site} for site in sites],
                                        value=launch_data["LaunchSite"].mode()[0],
                                        clearable=False,
                                    ),
                                    html.Label("Orbit", htmlFor="prediction-orbit"),
                                    dcc.Dropdown(
                                        id="prediction-orbit",
                                        options=[
                                            {"label": orbit, "value": orbit} for orbit in orbits
                                        ],
                                        value=launch_data["Orbit"].mode()[0],
                                        clearable=False,
                                    ),
                                    dcc.Checklist(
                                        id="prediction-options",
                                        options=[
                                            {"label": "Grid fins", "value": "grid_fins"},
                                            {"label": "Landing legs", "value": "legs"},
                                        ],
                                        value=["grid_fins", "legs"],
                                    ),
                                    html.Button(
                                        "Estimate probability",
                                        id="prediction-button",
                                        n_clicks=0,
                                    ),
                                    html.Output(id="prediction-result"),
                                    html.P(
                                        "Every model input is shown above. The data ends in "
                                        f"{launch_data['Date'].max():%B %Y}, so the estimate says "
                                        "nothing about later launches. It is an educational "
                                        "exercise and not operational guidance."
                                    ),
                                ]
                            ),
                        ],
                    ),
                    dcc.Tab(
                        label="Historical Analysis",
                        children=[
                            dcc.Graph(figure=annual_figure),
                            dcc.Graph(figure=outcome_figure),
                            dcc.Graph(figure=site_figure),
                            html.Label("Filter launch site", htmlFor="site-dropdown"),
                            dcc.Dropdown(
                                id="site-dropdown",
                                options=[{"label": "All sites", "value": "ALL"}]
                                + [{"label": site, "value": site} for site in sites],
                                value="ALL",
                                clearable=False,
                            ),
                            html.Label("Filter payload range", htmlFor="payload-slider"),
                            dcc.RangeSlider(
                                id="payload-slider",
                                min=min_payload,
                                max=max_payload,
                                step=250,
                                value=[min_payload, max_payload],
                            ),
                            dcc.Graph(id="success-payload-scatter-chart"),
                        ],
                    ),
                    dcc.Tab(
                        label="Model Diagnostics",
                        children=[
                            dcc.Graph(figure=model_figure),
                            dcc.Graph(figure=fold_figure),
                            dcc.Graph(figure=calibration_figure),
                            html.P(
                                f"Sigmoid calibration changed Brier score from "
                                f"{raw_calibration['Brier']:.3f} to "
                                f"{sigmoid_calibration['Brier']:.3f} "
                                f"({better_or_worse(*brier_change)}) and log loss from "
                                f"{raw_calibration['LogLoss']:.3f} to "
                                f"{sigmoid_calibration['LogLoss']:.3f} "
                                f"({better_or_worse(*log_loss_change)}). The application keeps "
                                "the uncalibrated model."
                            ),
                            dcc.Graph(figure=ablation_figure),
                            dcc.Graph(figure=importance_figure),
                            html.H2("Logistic regression errors"),
                            _html_table(
                                errors.to_dict("records"), "prediction-errors-table", limit=15
                            ),
                        ],
                    ),
                ]
            ),
        ],
        style={"maxWidth": "1150px", "margin": "0 auto", "padding": "24px"},
    )

    @app.callback(
        Output("success-payload-scatter-chart", "figure"),
        Input("site-dropdown", "value"),
        Input("payload-slider", "value"),
    )
    def update_scatter(selected_site: str, payload_range: list[int]):
        low, high = payload_range
        filtered = launch_data.loc[launch_data["PayloadMass"].between(low, high)]
        if selected_site != "ALL":
            filtered = filtered.loc[filtered["LaunchSite"] == selected_site]
        return px.scatter(
            filtered,
            x="PayloadMass",
            y="Class",
            color="Orbit",
            symbol="Reused",
            hover_data=["FlightNumber", "LaunchSite", "Date", "Flights"],
            labels={"PayloadMass": "Payload mass in kilograms", "Class": "Landing outcome"},
            title="Payload and recorded landing outcome",
        )

    @app.callback(
        Output("prediction-result", "children"),
        Input("prediction-button", "n_clicks"),
        State("prediction-flight", "value"),
        State("prediction-payload", "value"),
        State("prediction-booster-flights", "value"),
        State("prediction-site", "value"),
        State("prediction-orbit", "value"),
        State("prediction-options", "value"),
        prevent_initial_call=True,
    )
    def predict_landing(
        _clicks: int,
        flight_number: float | None,
        payload_mass: float | None,
        booster_flight_count: float | None,
        launch_site: str,
        orbit: str,
        options: list[str] | None,
    ):
        problems = input_problems(
            flight_number=flight_number,
            payload_mass=payload_mass,
            booster_flight_count=booster_flight_count,
        )
        if problems:
            return " ".join(problems)
        selected = set(options or [])
        launch = {
            "flight_number": flight_number,
            "payload_mass": payload_mass,
            "booster_flight_count": booster_flight_count,
            "launch_site": launch_site,
            "orbit": orbit,
        }
        row = prediction_record(
            **launch, grid_fins="grid_fins" in selected, legs="legs" in selected
        )
        probability = float(model.predict_proba(row)[0, 1])
        answer = f"Estimated landing probability: {probability:.1%}"
        warnings = extrapolation_warnings(launch_data, **launch)
        if warnings:
            answer += f". This is a guess beyond the data: {'; '.join(warnings)}."
        return answer

    return app


def serve(app: Dash) -> None:
    """Run the development server, reachable from this computer only unless HOST says otherwise."""
    app.run(
        debug=False,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8051")),
    )


def main() -> None:
    """Build the application and run the development server."""
    serve(create_app())


if __name__ == "__main__":
    main()
