from __future__ import annotations

import pytest

from spacex_falcon.model import (
    MODEL_FEATURES,
    extrapolation_warnings,
    prediction_record,
    train_temporal_model,
)


def test_temporal_evaluation_and_final_model(launch_data):
    model, report = train_temporal_model(launch_data)

    assert report.folds == 5
    assert report.evaluation_samples == 50
    assert 0 <= report.accuracy <= 1
    assert 0 <= report.brier <= 1
    assert hasattr(model, "predict_proba")


def test_prediction_record_is_accepted_by_model(launch_data):
    model, _report = train_temporal_model(launch_data)
    row = prediction_record(
        flight_number=91,
        payload_mass=2_000,
        booster_flight_count=2,
        orbit="LEO",
        launch_site="Site A",
        grid_fins=True,
        legs=True,
    )

    probability = model.predict_proba(row)[0, 1]

    assert list(row.columns) == MODEL_FEATURES
    assert probability == pytest.approx(float(probability))
    assert 0 <= probability <= 1


@pytest.mark.parametrize(("count", "reused"), [(1, False), (2, True)])
def test_reuse_follows_from_the_booster_flight_count(count, reused):
    row = prediction_record(
        flight_number=91,
        payload_mass=2_000,
        booster_flight_count=count,
        orbit="LEO",
        launch_site="Site A",
        grid_fins=True,
        legs=True,
    )

    assert bool(row.loc[0, "Reused"]) is reused


def test_unseen_site_and_orbit_are_flagged(launch_data):
    launch = {"flight_number": 91, "payload_mass": 2_000, "booster_flight_count": 1}

    seen = extrapolation_warnings(launch_data, **launch, orbit="LEO", launch_site="Site A")
    unseen = extrapolation_warnings(launch_data, **launch, orbit="MEO", launch_site="Site A")

    assert seen == []
    assert unseen == ["no launch in the data went from Site A to MEO"]
