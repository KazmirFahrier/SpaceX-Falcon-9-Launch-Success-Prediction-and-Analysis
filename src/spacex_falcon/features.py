"""Feature definitions for experiments and interactive inference."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    """Typed columns used by one model experiment."""

    name: str
    numeric: tuple[str, ...] = ()
    boolean: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()

    @property
    def columns(self) -> list[str]:
        return [*self.numeric, *self.boolean, *self.categorical]


TIME_ONLY = FeatureSpec(name="Time only", numeric=("FlightNumber",))

MISSION_ONLY = FeatureSpec(
    name="Mission characteristics",
    numeric=("PayloadMass",),
    categorical=("Orbit", "LaunchSite"),
)

MISSION_AND_BOOSTER = FeatureSpec(
    name="Mission and booster",
    numeric=("PayloadMass", "Flights"),
    boolean=("GridFins", "Reused", "Legs"),
    categorical=("Orbit", "LaunchSite"),
)

DEPLOYMENT_FEATURES = FeatureSpec(
    name="Explicit inference features",
    numeric=("FlightNumber", "PayloadMass", "Flights"),
    boolean=("GridFins", "Reused", "Legs"),
    categorical=("Orbit", "LaunchSite"),
)

# ReusedCount is left out on purpose. The source recorded it once, at the end of the period, so a
# booster's first flight already shows how often it was reused later. A positive count on a first
# flight means that the landing worked, which nobody could know before launch.
ALL_FEATURES = FeatureSpec(
    name="All historical features",
    numeric=("FlightNumber", "PayloadMass", "Flights", "Block"),
    boolean=("GridFins", "Reused", "Legs"),
    categorical=("Orbit", "LaunchSite", "BoosterVersion"),
)

HARDWARE_ONLY = FeatureSpec(name="Legs and grid fins only", boolean=("GridFins", "Legs"))

WITHOUT_HARDWARE = FeatureSpec(
    name="All explicit inputs without legs and grid fins",
    numeric=("FlightNumber", "PayloadMass", "Flights"),
    boolean=("Reused",),
    categorical=("Orbit", "LaunchSite"),
)

ABLATION_FEATURES = {
    "Time only": TIME_ONLY,
    "Mission only": MISSION_ONLY,
    "Mission and booster": MISSION_AND_BOOSTER,
    "All explicit inputs": DEPLOYMENT_FEATURES,
    "All historical features": ALL_FEATURES,
    "Legs and grid fins only": HARDWARE_ONLY,
    "Explicit without legs and grid fins": WITHOUT_HARDWARE,
}

# Columns that can give away how a flight ended. No feature set may use them.
REVEALS_OUTCOME = frozenset({"Class", "Outcome", "LandingPad", "ReusedCount"})
