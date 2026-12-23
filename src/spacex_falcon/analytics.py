"""DuckDB backed analytical queries."""

from __future__ import annotations

import duckdb
import pandas as pd

from spacex_falcon.outcomes import outcome_group


def query_launches(data: pd.DataFrame, sql: str) -> pd.DataFrame:
    """Run SQL against launch records in a temporary in memory database.

    The statement is executed as given, so only pass SQL written in this project.
    """
    connection = duckdb.connect(database=":memory:")
    try:
        connection.register("launch_records", data)
        return connection.execute(sql).fetchdf()
    finally:
        connection.close()


def modeling_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Build the ordered analytical frame used by experiments."""
    return query_launches(
        data,
        """
        SELECT
            *,
            EXTRACT(YEAR FROM CAST(Date AS DATE))::INTEGER AS LaunchYear,
            CASE
                WHEN FlightNumber <= 30 THEN 'Early'
                WHEN FlightNumber <= 60 THEN 'Middle'
                ELSE 'Recent'
            END AS HistoricalPeriod
        FROM launch_records
        ORDER BY FlightNumber
        """,
    )


def yearly_success(data: pd.DataFrame) -> pd.DataFrame:
    """Return annual launch volume and landing success rate."""
    return query_launches(
        data,
        """
        SELECT
            EXTRACT(YEAR FROM CAST(Date AS DATE))::INTEGER AS LaunchYear,
            COUNT(*)::INTEGER AS Launches,
            AVG(Class) AS SuccessRate
        FROM launch_records
        GROUP BY 1
        ORDER BY 1
        """,
    )


def yearly_outcomes(data: pd.DataFrame) -> pd.DataFrame:
    """Count launches per year in each outcome group.

    A recovery rate alone cannot show why a booster was not recovered.
    """
    return query_launches(
        data.assign(OutcomeGroup=outcome_group(data["Outcome"])),
        """
        SELECT
            EXTRACT(YEAR FROM CAST(Date AS DATE))::INTEGER AS LaunchYear,
            OutcomeGroup,
            COUNT(*)::INTEGER AS Launches
        FROM launch_records
        GROUP BY 1, 2
        ORDER BY 1, 2
        """,
    )


def site_success(data: pd.DataFrame) -> pd.DataFrame:
    """Return launch site volume and success rate."""
    return query_launches(
        data,
        """
        SELECT
            LaunchSite,
            COUNT(*)::INTEGER AS Launches,
            AVG(Class) AS SuccessRate
        FROM launch_records
        GROUP BY LaunchSite
        ORDER BY LaunchSite
        """,
    )
