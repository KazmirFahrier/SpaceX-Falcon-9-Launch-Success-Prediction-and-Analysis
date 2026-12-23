from __future__ import annotations

import pandas as pd
import pytest

from spacex_falcon.outcomes import landing_attempted, outcome_breakdown, outcome_group


def test_outcomes_separate_failures_from_missing_attempts():
    outcomes = pd.Series(["True RTLS", "False ASDS", "None None", "None ASDS"])

    assert outcome_group(outcomes).tolist() == [
        "Landed",
        "Tried and failed",
        "No landing attempt",
        "Lost before landing",
    ]
    assert landing_attempted(outcomes).tolist() == [True, True, False, False]


@pytest.mark.parametrize("value", ["Maybe ASDS", None])
def test_unknown_outcomes_are_rejected(value):
    with pytest.raises(ValueError, match="Unknown landing outcomes"):
        outcome_group(pd.Series(["True RTLS", value]))


def test_breakdown_covers_every_launch(launch_data):
    assert outcome_breakdown(launch_data)["Launches"].sum() == len(launch_data)
