"""M8 facade for recipe activation readiness adjudication and coil switch rulings."""

from .contracts import (
    ALREADY_TARGET_RECIPE,
    BLOCKED_COVERAGE,
    PIN_ENTRY_RECIPE,
    SWITCH_TO_NEW_RECIPE,
    CoilSwitchDecision,
    RecipeActivationDecision,
    RecipeReadinessError,
    ZoneCoverage,
)
from .service import RecipeActivationAdjudicator

__all__ = [
    "ALREADY_TARGET_RECIPE",
    "BLOCKED_COVERAGE",
    "PIN_ENTRY_RECIPE",
    "SWITCH_TO_NEW_RECIPE",
    "CoilSwitchDecision",
    "RecipeActivationAdjudicator",
    "RecipeActivationDecision",
    "RecipeReadinessError",
    "ZoneCoverage",
]
