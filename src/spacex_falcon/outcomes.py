"""What the recorded landing outcomes mean.

The course label ``Class`` is 1 when the booster came down under control and 0 for everything
else. "Everything else" mixes boosters that tried to land and failed with boosters that were never
meant to land, so the study also reports the groups below.
"""

from __future__ import annotations

import pandas as pd

LANDED = "Landed"
FAILED = "Tried and failed"
NO_ATTEMPT = "No landing attempt"
LOST_EARLIER = "Lost before landing"

OUTCOME_GROUPS = (LANDED, FAILED, NO_ATTEMPT, LOST_EARLIER)

_GROUP_BY_OUTCOME = {
    "True ASDS": LANDED,
    "True RTLS": LANDED,
    "True Ocean": LANDED,
    "False ASDS": FAILED,
    "False RTLS": FAILED,
    "False Ocean": FAILED,
    "None None": NO_ATTEMPT,
    "None ASDS": LOST_EARLIER,
}


def outcome_group(outcome: pd.Series) -> pd.Series:
    """Map each recorded outcome code to its group."""
    unknown = sorted(set(outcome.dropna().unique()).difference(_GROUP_BY_OUTCOME))
    if unknown or outcome.isna().any():
        raise ValueError(f"Unknown landing outcomes: {', '.join(unknown) or 'missing values'}")
    return outcome.map(_GROUP_BY_OUTCOME)


def landing_attempted(outcome: pd.Series) -> pd.Series:
    """Flag launches whose booster reached the landing phase and tried to land."""
    return outcome_group(outcome).isin([LANDED, FAILED])


def outcome_breakdown(data: pd.DataFrame) -> pd.DataFrame:
    """Count launches by outcome code, group, and course label."""
    table = data.assign(OutcomeGroup=outcome_group(data["Outcome"]))
    counts = table.groupby(["Class", "OutcomeGroup", "Outcome"]).size().rename("Launches")
    return counts.reset_index().sort_values(["Class", "Launches"], ascending=[False, False])
