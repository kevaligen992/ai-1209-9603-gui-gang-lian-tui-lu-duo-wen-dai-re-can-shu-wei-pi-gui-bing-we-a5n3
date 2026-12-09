"""Contracts for recipe activation readiness adjudication and coil switch rulings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from anneal_zone_batch.furnace_strip_feed.contracts import VALID_ZONES


class RecipeReadinessError(ValueError):
    """Raised when a recipe activation is blocked by incomplete trial measurement coverage."""

    def __init__(self, message: str, decision: Dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.decision: Dict[str, Any] = decision or {}


# Coil-level ruling labels.
PIN_ENTRY_RECIPE = "PIN_ENTRY_RECIPE"
SWITCH_TO_NEW_RECIPE = "SWITCH_TO_NEW_RECIPE"
BLOCKED_COVERAGE = "BLOCKED_COVERAGE"
ALREADY_TARGET_RECIPE = "ALREADY_TARGET_RECIPE"

# Furnace lifecycle statuses that mean the coil is still inside the furnace.
IN_FURNACE_STATUSES = frozenset(
    {"IN_FURNACE", "ON_LINE", "FURNACE", "IN_PROCESS", "ACTIVE", "PROCESSING"}
)
WAITING_STATUSES = frozenset({"WAITING", "NOT_ENTERED", "PENDING", "QUEUED", "READY"})


@dataclass(frozen=True)
class ZoneCoverage:
    """Valid-measurement coverage for one furnace temperature zone during a trial run."""

    zone_code: str
    valid_points: int
    masked_points: int
    required_points: int
    covered: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "zone_code": self.zone_code,
            "valid_points": self.valid_points,
            "masked_points": self.masked_points,
            "required_points": self.required_points,
            "covered": self.covered,
        }


@dataclass(frozen=True)
class CoilSwitchDecision:
    """Adjudication ruling for a single coil during a recipe version switch."""

    coil_id: str
    decision: str
    effective_recipe_rev: int | None
    entry_recipe_rev: int | None = None
    furnace_status: str = "UNKNOWN"
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coil_id": self.coil_id,
            "decision": self.decision,
            "effective_recipe_rev": self.effective_recipe_rev,
            "entry_recipe_rev": self.entry_recipe_rev,
            "furnace_status": self.furnace_status,
            "reason": self.reason,
            "switchable": self.decision in (SWITCH_TO_NEW_RECIPE, ALREADY_TARGET_RECIPE),
            "pinned": self.decision == PIN_ENTRY_RECIPE,
            "blocked": self.decision == BLOCKED_COVERAGE,
        }


@dataclass(frozen=True)
class RecipeActivationDecision:
    """Aggregate readiness ruling for promoting a new recipe revision."""

    recipe_rev: int
    active_recipe_rev: int
    activation_allowed: bool
    min_valid_points_per_zone: int
    coverage: Dict[str, ZoneCoverage]
    coil_decisions: Tuple[CoilSwitchDecision, ...] = field(default_factory=tuple)
    reasons: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def missing_zones(self) -> Tuple[str, ...]:
        return tuple(z for z in VALID_ZONES if not self.coverage[z].covered)

    @property
    def switchable_coils(self) -> Tuple[str, ...]:
        return tuple(d.coil_id for d in self.coil_decisions if d.decision == SWITCH_TO_NEW_RECIPE)

    @property
    def pinned_coils(self) -> Tuple[str, ...]:
        return tuple(d.coil_id for d in self.coil_decisions if d.decision == PIN_ENTRY_RECIPE)

    @property
    def blocked_coils(self) -> Tuple[str, ...]:
        return tuple(d.coil_id for d in self.coil_decisions if d.decision == BLOCKED_COVERAGE)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recipe_rev": self.recipe_rev,
            "target_recipe_rev": self.recipe_rev,
            "active_recipe_rev": self.active_recipe_rev,
            "activation_allowed": self.activation_allowed,
            "allowed": self.activation_allowed,
            "ready": self.activation_allowed,
            "min_valid_points_per_zone": self.min_valid_points_per_zone,
            "coverage": {z: c.to_dict() for z, c in self.coverage.items()},
            "missing_zones": list(self.missing_zones),
            "reasons": list(self.reasons),
            "coil_decisions": [d.to_dict() for d in self.coil_decisions],
            "coils": [d.to_dict() for d in self.coil_decisions],
            "switchable_coils": list(self.switchable_coils),
            "pinned_coils": list(self.pinned_coils),
            "blocked_coils": list(self.blocked_coils),
        }
