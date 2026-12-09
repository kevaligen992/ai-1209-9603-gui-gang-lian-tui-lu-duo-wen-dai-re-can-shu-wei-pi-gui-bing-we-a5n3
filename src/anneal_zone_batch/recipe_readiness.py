"""Compatibility facade for recipe activation readiness adjudication."""

from .recipe_adjudication.contracts import (
    ALREADY_TARGET_RECIPE,
    BLOCKED_COVERAGE,
    IN_FURNACE_STATUSES,
    PIN_ENTRY_RECIPE,
    SWITCH_TO_NEW_RECIPE,
    WAITING_STATUSES,
    CoilSwitchDecision,
    RecipeActivationDecision,
    RecipeReadinessError,
    ZoneCoverage,
)
from .recipe_adjudication.service import RecipeActivationAdjudicator

__all__ = [
    "ALREADY_TARGET_RECIPE",
    "BLOCKED_COVERAGE",
    "IN_FURNACE_STATUSES",
    "PIN_ENTRY_RECIPE",
    "SWITCH_TO_NEW_RECIPE",
    "WAITING_STATUSES",
    "CoilSwitchDecision",
    "RecipeActivationAdjudicator",
    "RecipeActivationDecision",
    "RecipeReadinessError",
    "ZoneCoverage",
]
