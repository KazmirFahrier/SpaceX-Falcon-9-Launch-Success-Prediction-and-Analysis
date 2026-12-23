from __future__ import annotations

import pytest

from spacex_falcon.dashboard import serve


def _component_ids(component):
    found = set()
    component_id = getattr(component, "id", None)
    if component_id:
        found.add(component_id)
    children = getattr(component, "children", None)
    if children is None:
        return found
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        if hasattr(child, "children") or getattr(child, "id", None):
            found.update(_component_ids(child))
    return found


def test_dashboard_builds_with_analysis_and_prediction_controls(dashboard_app):
    ids = _component_ids(dashboard_app.layout)

    assert dashboard_app.server is not None
    assert "success-payload-scatter-chart" in ids
    assert "model-results-table" in ids
    assert "prediction-errors-table" in ids
    assert "failure-detection-table" in ids
    assert "prediction-booster-flights" in ids
    assert "prediction-button" in ids
    assert "prediction-result" in ids


def _predict(app, **changes) -> str:
    values = {
        "prediction-flight": 41,
        "prediction-payload": 2_000,
        "prediction-booster-flights": 2,
        "prediction-site": "Site A",
        "prediction-orbit": "LEO",
        "prediction-options": ["grid_fins", "legs"],
    } | changes
    response = app.server.test_client().post(
        "/_dash-update-component",
        json={
            "output": "prediction-result.children",
            "outputs": {"id": "prediction-result", "property": "children"},
            "inputs": [{"id": "prediction-button", "property": "n_clicks", "value": 1}],
            "state": [
                {"id": name, "property": "value", "value": value} for name, value in values.items()
            ],
            "changedPropIds": ["prediction-button.n_clicks"],
        },
    )
    assert response.status_code == 200
    return response.get_json()["response"]["prediction-result"]["children"]


def test_prediction_callback_returns_probability(dashboard_app):
    answer = _predict(dashboard_app)

    assert "Estimated landing probability" in answer
    assert "beyond the data" not in answer


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("prediction-payload", -5, "payload mass"),
        ("prediction-payload", None, "payload mass"),
        ("prediction-flight", 0, "launch number"),
        ("prediction-flight", 1.5, "launch number"),
        ("prediction-booster-flights", 0, "booster flight count"),
    ],
)
def test_prediction_callback_refuses_impossible_launches(dashboard_app, field, value, message):
    answer = _predict(dashboard_app, **{field: value})

    assert message in answer
    assert "probability" not in answer


def test_prediction_callback_warns_beyond_the_data(dashboard_app):
    answer = _predict(dashboard_app, **{"prediction-flight": 400, "prediction-payload": 50_000})

    assert "Estimated landing probability" in answer
    assert "launch 400 is more than 10 launches after the last one in the data (90)" in answer
    assert "payloads from 500 to 11,625 kg" in answer


def test_stylesheet_is_linked_and_served(dashboard_app):
    client = dashboard_app.server.test_client()

    assert "assets/style.css" in client.get("/").get_data(as_text=True)
    assert client.get("/assets/style.css").status_code == 200


def test_development_server_is_local_unless_host_is_set(dashboard_app, monkeypatch):
    hosts = []
    monkeypatch.setattr(dashboard_app, "run", lambda **options: hosts.append(options["host"]))
    monkeypatch.delenv("HOST", raising=False)
    serve(dashboard_app)
    monkeypatch.setenv("HOST", "0.0.0.0")
    serve(dashboard_app)

    assert hosts == ["127.0.0.1", "0.0.0.0"]
