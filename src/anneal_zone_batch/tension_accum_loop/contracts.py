"""Public contracts for strip tension parameter accumulation and gradient capping."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


class TensionLoopError(ValueError):
    """Raised when tension accumulator parameters or step transitions are invalid."""


class StaleAccumulatorRevisionError(TensionLoopError):
    """Raised when attempting to update an invalidated or rolled-back recipe revision."""


@dataclass(frozen=True)
class TensionLoopConfig:
    """Hyperparameters governing tension parameter steps, decay, and norm capping."""

    learning_rate: float = 0.04
    thermal_decay_rate: float = 0.94
    max_gradient_norm: float = 2.5
    target_temp_c: Dict[str, float] = field(
        default_factory=lambda: {"heating": 820.0, "soaking": 850.0, "slow_cool": 610.0}
    )
    target_tension_mpa: Dict[str, float] = field(
        default_factory=lambda: {"heating": 28.0, "soaking": 19.5, "slow_cool": 24.0}
    )


@dataclass(frozen=True)
class TensionParameterState:
    """Current annealed tension trim vector bound to a specific recipe revision."""

    recipe_rev: int
    heating_gain: float = 1.0
    soaking_trim: float = 0.0
    slow_cool_tension: float = 24.0
    residual_stress_bias: float = 0.0
    step_count: int = 0
    last_grad_norm: float = 0.0
    clipped_steps: int = 0
    retired: bool = False

    def as_vector(self) -> Tuple[float, float, float, float]:
        return (
            self.heating_gain,
            self.soaking_trim,
            self.slow_cool_tension,
            self.residual_stress_bias,
        )


@dataclass(frozen=True)
class TensionGradientAccum:
    """Associative weighted gradient buffer for micro-batch vs full-batch step equivalence."""

    recipe_rev: int
    total_weight: float = 0.0
    weighted_grad_heating: float = 0.0
    weighted_grad_soaking: float = 0.0
    weighted_grad_slow_cool: float = 0.0
    weighted_grad_stress: float = 0.0
    active_zone_count: int = 0

    def mean_gradient(self) -> Tuple[float, float, float, float]:
        if self.total_weight <= 1e-18:
            return (0.0, 0.0, 0.0, 0.0)
        return (
            self.weighted_grad_heating / self.total_weight,
            self.weighted_grad_soaking / self.total_weight,
            self.weighted_grad_slow_cool / self.total_weight,
            self.weighted_grad_stress / self.total_weight,
        )
