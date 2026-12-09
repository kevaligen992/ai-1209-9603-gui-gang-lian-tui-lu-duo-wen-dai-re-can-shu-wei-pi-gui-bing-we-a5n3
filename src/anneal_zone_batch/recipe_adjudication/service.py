"""Trial coverage assessment and coil-level recipe switch adjudication."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from anneal_zone_batch.furnace_strip_feed.contracts import IntakePolicy, VALID_ZONES
from anneal_zone_batch.furnace_strip_feed.service import FurnaceStripFeedService
from anneal_zone_batch.thermal_pad_filter.service import ThermalPadFilterService

from .contracts import (
    ALREADY_TARGET_RECIPE,
    BLOCKED_COVERAGE,
    IN_FURNACE_STATUSES,
    PIN_ENTRY_RECIPE,
    SWITCH_TO_NEW_RECIPE,
    WAITING_STATUSES,
    CoilSwitchDecision,
    RecipeActivationDecision,
    ZoneCoverage,
)


class RecipeActivationAdjudicator:
    """Decides whether a new recipe may be activated and which coils may switch.

    A recipe is activation-ready only when every furnace temperature zone has at least
    ``min_valid_points_per_zone`` effective (non-dummy, finite, positive-weight) measurement
    points in the trial run. Coils already inside the furnace remain pinned to the recipe
    revision captured at entry; only waiting/not-yet-entered coils are eligible for the new
    revision, and only when coverage is complete.
    """

    def __init__(
        self,
        feed: FurnaceStripFeedService | None = None,
        pad_filter: ThermalPadFilterService | None = None,
        min_valid_points_per_zone: int = 1,
    ) -> None:
        self._feed = feed or FurnaceStripFeedService()
        self._pad_filter = pad_filter or ThermalPadFilterService()
        self._default_min_points = max(1, int(min_valid_points_per_zone))

    def assess_zone_coverage(
        self,
        records: Iterable[Mapping[str, Any] | Any],
        min_valid_points_per_zone: int | None = None,
    ) -> Dict[str, ZoneCoverage]:
        """Count effective valid measurement points per zone in a trial telemetry set."""
        required = int(
            self._default_min_points if min_valid_points_per_zone is None else min_valid_points_per_zone
        )
        record_list = list(records)
        policy = IntakePolicy(micro_batch_size=max(1, len(record_list)))
        intake = self._feed.ingest_and_slice(record_list, policy=policy, shard_prefix="trial-coverage")
        admitted = [sample for slice_report in intake.slices for sample in slice_report.samples]
        conditioned, _ = self._pad_filter.condition_batch(admitted)

        valid_counts: Dict[str, int] = {zone: 0 for zone in VALID_ZONES}
        masked_counts: Dict[str, int] = {zone: 0 for zone in VALID_ZONES}
        for item in conditioned:
            if item.mask_flag == 1 and item.effective_weight > 0.0:
                valid_counts[item.zone_code] = valid_counts.get(item.zone_code, 0) + 1
            else:
                masked_counts[item.zone_code] = masked_counts.get(item.zone_code, 0) + 1

        return {
            zone: ZoneCoverage(
                zone_code=zone,
                valid_points=valid_counts[zone],
                masked_points=masked_counts[zone],
                required_points=required,
                covered=valid_counts[zone] >= required,
            )
            for zone in VALID_ZONES
        }

    @staticmethod
    def _coil_info(
        coil_id: str,
        roster: Mapping[str, Any] | str | None,
        known: Any,
    ) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "coil_id": coil_id,
            "entry_recipe_rev": None,
            "furnace_status": "UNKNOWN",
            "in_furnace": None,
        }
        if known is not None:
            if isinstance(known, Mapping):
                info["entry_recipe_rev"] = known.get("entry_recipe_rev")
                info["furnace_status"] = str(known.get("furnace_status") or "IN_FURNACE")
                if "in_furnace" in known:
                    info["in_furnace"] = known.get("in_furnace")
            else:
                info["entry_recipe_rev"] = getattr(known, "entry_recipe_rev", None)
                info["furnace_status"] = getattr(known, "coil_status", "IN_FURNACE")
        if isinstance(roster, str):
            # A bare coil id merely asks to include the coil. Registry-derived furnace status
            # wins for already-bound coils; unknown roster coils default to waiting/queued.
            if info["furnace_status"] == "UNKNOWN" and info["entry_recipe_rev"] is None:
                info["furnace_status"] = "WAITING"
                info["in_furnace"] = False
        elif isinstance(roster, Mapping):
            if roster.get("entry_recipe_rev") is not None:
                info["entry_recipe_rev"] = int(roster["entry_recipe_rev"])
            if roster.get("recipe_rev") is not None and info["entry_recipe_rev"] is None:
                info["entry_recipe_rev"] = int(roster["recipe_rev"])
            status = roster.get("furnace_status") or roster.get("status")
            if status:
                info["furnace_status"] = str(status).upper()
            if "in_furnace" in roster:
                info["in_furnace"] = bool(roster["in_furnace"])
            elif "entered" in roster:
                info["in_furnace"] = bool(roster["entered"])
        if info["entry_recipe_rev"] is not None:
            info["entry_recipe_rev"] = int(info["entry_recipe_rev"])
        return info

    def adjudicate(
        self,
        recipe_rev: int,
        trial_records: Iterable[Mapping[str, Any] | Any],
        coil_roster: Sequence[Mapping[str, Any] | str] | None = None,
        known_entries: Sequence[Any] | None = None,
        active_recipe_rev: int = 1,
        min_valid_points_per_zone: int | None = None,
    ) -> RecipeActivationDecision:
        """Produce the activation readiness report and per-coil switch rulings."""
        target_rev = int(recipe_rev)
        coverage = self.assess_zone_coverage(trial_records, min_valid_points_per_zone)
        missing = tuple(zone for zone in VALID_ZONES if not coverage[zone].covered)
        allowed = target_rev >= 1 and not missing

        reasons = tuple(
            f"zone {zone} has {coverage[zone].valid_points} valid measurement point(s) "
            f"< required {coverage[zone].required_points}"
            for zone in missing
        )

        coils: Dict[str, Dict[str, Any]] = {}
        for entry in known_entries or ():
            cid = str(getattr(entry, "coil_id", ""))
            if cid:
                coils[cid] = self._coil_info(cid, None, entry)
        for item in coil_roster or ():
            if isinstance(item, str):
                cid = item
                roster_item: Mapping[str, Any] | str = item
            elif isinstance(item, Mapping):
                cid = str(item.get("coil_id") or item.get("coil") or "").strip()
                roster_item = item
            else:
                continue
            if not cid:
                continue
            known = coils.get(cid)
            coils[cid] = self._coil_info(cid, roster_item, known)

        decisions: list[CoilSwitchDecision] = []
        for cid in sorted(coils):
            info = coils[cid]
            status = str(info.get("furnace_status") or "UNKNOWN").upper()
            entry_rev = info.get("entry_recipe_rev")
            explicit_in_furnace = info.get("in_furnace")
            if explicit_in_furnace is not None:
                in_furnace = bool(explicit_in_furnace)
            else:
                in_furnace = status in IN_FURNACE_STATUSES or (
                    entry_rev is not None and status not in WAITING_STATUSES
                )

            if in_furnace:
                effective = int(entry_rev) if entry_rev is not None else int(active_recipe_rev)
                if effective == target_rev:
                    decisions.append(
                        CoilSwitchDecision(
                            coil_id=cid,
                            decision=ALREADY_TARGET_RECIPE,
                            effective_recipe_rev=effective,
                            entry_recipe_rev=entry_rev,
                            furnace_status=status,
                            reason=f"in-furnace coil already bound to recipe_rev={effective}",
                        )
                    )
                else:
                    decisions.append(
                        CoilSwitchDecision(
                            coil_id=cid,
                            decision=PIN_ENTRY_RECIPE,
                            effective_recipe_rev=effective,
                            entry_recipe_rev=entry_rev,
                            furnace_status=status,
                            reason=(
                                f"in-furnace coil keeps entry-time recipe_rev={effective}; "
                                "late supplementary reports stay pinned"
                            ),
                        )
                    )
            elif allowed:
                decisions.append(
                    CoilSwitchDecision(
                        coil_id=cid,
                        decision=SWITCH_TO_NEW_RECIPE,
                        effective_recipe_rev=target_rev,
                        entry_recipe_rev=entry_rev,
                        furnace_status=status,
                        reason=f"waiting coil may enter under adjudicated recipe_rev={target_rev}",
                    )
                )
            else:
                decisions.append(
                    CoilSwitchDecision(
                        coil_id=cid,
                        decision=BLOCKED_COVERAGE,
                        effective_recipe_rev=None,
                        entry_recipe_rev=entry_rev,
                        furnace_status=status,
                        reason=f"trial coverage incomplete in zones: {', '.join(missing)}",
                    )
                )

        required = coverage[VALID_ZONES[0]].required_points if coverage else self._default_min_points
        return RecipeActivationDecision(
            recipe_rev=target_rev,
            active_recipe_rev=int(active_recipe_rev),
            activation_allowed=allowed,
            min_valid_points_per_zone=required,
            coverage=coverage,
            coil_decisions=tuple(decisions),
            reasons=reasons,
        )
