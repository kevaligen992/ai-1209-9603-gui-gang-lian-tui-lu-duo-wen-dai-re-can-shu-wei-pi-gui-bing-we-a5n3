"""Strip tension parameter step accumulation, scaled L2 clipping, and recipe isolation."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple

from anneal_zone_batch.zone_heat_reducer.contracts import ShardReductionEnvelope

from .contracts import (
    StaleAccumulatorRevisionError,
    TensionGradientAccum,
    TensionLoopConfig,
    TensionLoopError,
    TensionParameterState,
)


def clip_gradient_vector(
    grad: Tuple[float, float, float, float],
    max_norm: float,
) -> Tuple[Tuple[float, float, float, float], float, bool]:
    """Scale gradient vector using max-abs factored L2 norm to prevent overflow."""
    if max_norm <= 0.0 or not math.isfinite(max_norm):
        raise TensionLoopError("max_gradient_norm must be finite and > 0")
    cleaned = [float(v) if math.isfinite(float(v)) else 0.0 for v in grad]
    peak = max((abs(v) for v in cleaned), default=0.0)
    if peak == 0.0:
        return (0.0, 0.0, 0.0, 0.0), 0.0, False
    scaled_sq = sum((v / peak) ** 2 for v in cleaned)
    norm = peak * math.sqrt(scaled_sq)
    if not math.isfinite(norm) or norm > max_norm:
        scale = max_norm / norm if math.isfinite(norm) and norm > 0.0 else 0.0
        if not math.isfinite(norm):
            clipped = tuple((v / peak) * (max_norm / math.sqrt(len(cleaned))) for v in cleaned)
            return (clipped[0], clipped[1], clipped[2], clipped[3]), max_norm, True
        clipped = tuple(v * scale for v in cleaned)
        return (clipped[0], clipped[1], clipped[2], clipped[3]), norm, True
    return (cleaned[0], cleaned[1], cleaned[2], cleaned[3]), norm, False


class TensionAccumLoopService:
    """Manages per-recipe tension parameter evolution and micro-batch gradient accumulation."""

    def __init__(self, config: TensionLoopConfig | None = None, active_recipe_rev: int = 1) -> None:
        self._config = config or TensionLoopConfig()
        if self._config.learning_rate <= 0.0 or not math.isfinite(self._config.learning_rate):
            raise TensionLoopError("learning_rate must be finite and > 0")
        if not (0.0 < self._config.thermal_decay_rate <= 1.0):
            raise TensionLoopError("thermal_decay_rate must be in (0, 1]")
        self._active_recipe_rev = active_recipe_rev
        self._states: Dict[int, TensionParameterState] = {
            active_recipe_rev: TensionParameterState(recipe_rev=active_recipe_rev)
        }
        self._retired_revs: set[int] = set()

    @property
    def config(self) -> TensionLoopConfig:
        return self._config

    @property
    def active_recipe_rev(self) -> int:
        return self._active_recipe_rev

    def get_state(self, recipe_rev: int | None = None) -> TensionParameterState:
        rev = self._active_recipe_rev if recipe_rev is None else recipe_rev
        if rev in self._retired_revs:
            raise StaleAccumulatorRevisionError(f"recipe_rev={rev} has been rolled back and retired")
        if rev not in self._states:
            self._states[rev] = TensionParameterState(recipe_rev=rev)
        return self._states[rev]

    def set_state(self, state: TensionParameterState) -> None:
        if state.recipe_rev in self._retired_revs:
            raise StaleAccumulatorRevisionError(f"cannot restore retired recipe_rev={state.recipe_rev}")
        self._states[state.recipe_rev] = state
        self._active_recipe_rev = state.recipe_rev

    def restore_persisted_state(self, state: TensionParameterState) -> None:
        """Load a WAL-ledger state after process restart without changing the active revision."""
        self._retired_revs.discard(state.recipe_rev)
        self._states[state.recipe_rev] = state

    def mark_revision_retired(self, recipe_rev: int) -> None:
        """Mark a recipe revision as rolled back (restart recovery) and drop its live state."""
        rev = int(recipe_rev)
        self._retired_revs.add(rev)
        self._states.pop(rev, None)

    def compute_envelope_gradient(
        self,
        envelope: ShardReductionEnvelope,
        state: TensionParameterState | None = None,
    ) -> TensionGradientAccum:
        """Compute weighted parameter gradient from a reduced furnace zone envelope."""
        rev = envelope.recipe_rev
        if rev in self._retired_revs:
            raise StaleAccumulatorRevisionError(f"envelope carries retired recipe_rev={rev}")
        ref_state = state or self.get_state(rev)

        total_w = 0.0
        wg_heat = 0.0
        wg_soak = 0.0
        wg_cool = 0.0
        wg_stress = 0.0
        active_zones = 0

        for zone_code, stats in envelope.zone_stats.items():
            if stats.degenerate or stats.total_weight <= 1e-18:
                continue
            active_zones += 1
            w = stats.total_weight
            total_w += w
            t_err = stats.mean_temp_c - self._config.target_temp_c.get(zone_code, stats.mean_temp_c)
            tens_err = stats.mean_tension_mpa - self._config.target_tension_mpa.get(zone_code, stats.mean_tension_mpa)
            if zone_code == "heating":
                wg_heat += w * (0.01 * t_err + 0.05 * stats.mean_flux_kw_m2)
            elif zone_code == "soaking":
                wg_soak += w * (0.015 * t_err + 0.02 * (ref_state.soaking_trim - tens_err))
            elif zone_code == "slow_cool":
                wg_cool += w * (0.02 * tens_err - 0.005 * t_err)
            wg_stress += w * (0.04 * stats.mean_residual_stress_mpa)

        return TensionGradientAccum(
            recipe_rev=rev,
            total_weight=total_w,
            weighted_grad_heating=wg_heat,
            weighted_grad_soaking=wg_soak,
            weighted_grad_slow_cool=wg_cool,
            weighted_grad_stress=wg_stress,
            active_zone_count=active_zones,
        )

    def merge_gradients(self, grads: Iterable[TensionGradientAccum]) -> TensionGradientAccum:
        """Combine micro-batch gradient buffers so multi-slice steps match full-batch steps."""
        grad_list = list(grads)
        if not grad_list:
            return TensionGradientAccum(recipe_rev=self._active_recipe_rev)
        rev = grad_list[0].recipe_rev
        for item in grad_list:
            if item.recipe_rev != rev:
                raise TensionLoopError(f"cannot merge gradients across revisions: {rev} vs {item.recipe_rev}")
        return TensionGradientAccum(
            recipe_rev=rev,
            total_weight=sum(g.total_weight for g in grad_list),
            weighted_grad_heating=sum(g.weighted_grad_heating for g in grad_list),
            weighted_grad_soaking=sum(g.weighted_grad_soaking for g in grad_list),
            weighted_grad_slow_cool=sum(g.weighted_grad_slow_cool for g in grad_list),
            weighted_grad_stress=sum(g.weighted_grad_stress for g in grad_list),
            active_zone_count=max((g.active_zone_count for g in grad_list), default=0),
        )

    def apply_gradient_step(self, grad_accum: TensionGradientAccum) -> TensionParameterState:
        """Apply one thermal-decayed, norm-clipped tension parameter update."""
        rev = grad_accum.recipe_rev
        if rev in self._retired_revs:
            raise StaleAccumulatorRevisionError(f"cannot step retired recipe_rev={rev}")
        cur = self.get_state(rev)
        if grad_accum.total_weight <= 1e-18:
            return cur

        raw_grad = grad_accum.mean_gradient()
        clipped_grad, raw_norm, was_clipped = clip_gradient_vector(raw_grad, self._config.max_gradient_norm)

        decay = self._config.thermal_decay_rate
        lr = self._config.learning_rate
        next_heat = cur.heating_gain * decay + (1.0 - decay) * 1.0 - lr * clipped_grad[0]
        next_soak = cur.soaking_trim * decay - lr * clipped_grad[1]
        next_cool = cur.slow_cool_tension * decay + (1.0 - decay) * 24.0 - lr * clipped_grad[2]
        next_stress = cur.residual_stress_bias * decay - lr * clipped_grad[3]

        updated = TensionParameterState(
            recipe_rev=rev,
            heating_gain=next_heat,
            soaking_trim=next_soak,
            slow_cool_tension=next_cool,
            residual_stress_bias=next_stress,
            step_count=cur.step_count + 1,
            last_grad_norm=raw_norm,
            clipped_steps=cur.clipped_steps + (1 if was_clipped else 0),
            retired=False,
        )
        self._states[rev] = updated
        self._active_recipe_rev = rev
        return updated

    def step_envelopes(self, envelopes: Sequence[ShardReductionEnvelope]) -> TensionParameterState:
        """Synchronously accumulate gradients over micro-batch envelopes and apply one step."""
        if not envelopes:
            return self.get_state()
        rev = envelopes[0].recipe_rev
        base_state = self.get_state(rev)
        grads = [self.compute_envelope_gradient(env, state=base_state) for env in envelopes]
        combined = self.merge_gradients(grads)
        return self.apply_gradient_step(combined)

    def rollback_to_recipe(self, target_recipe_rev: int) -> Tuple[int, Tuple[int, ...]]:
        """Isolate and retire all accumulated parameter states newer than target_recipe_rev."""
        if target_recipe_rev < 1:
            raise TensionLoopError("target_recipe_rev must be >= 1")
        purged = sorted(rev for rev in list(self._states.keys()) if rev > target_recipe_rev)
        for rev in purged:
            del self._states[rev]
            self._retired_revs.add(rev)
        self._retired_revs.discard(target_recipe_rev)
        if target_recipe_rev not in self._states:
            self._states[target_recipe_rev] = TensionParameterState(recipe_rev=target_recipe_rev)
        self._active_recipe_rev = target_recipe_rev
        return target_recipe_rev, tuple(purged)
