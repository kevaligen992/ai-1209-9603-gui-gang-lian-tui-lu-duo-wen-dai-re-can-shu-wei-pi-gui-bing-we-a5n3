# Technical Specification: `anneal_zone_batch`

## 1. Domain Data Contracts

### 1.1 Furnace Zones & Canonical Key

Each telemetry sample belongs to one of three zones: `heating`, `soaking`, or `slow_cool`.
Every sample is uniquely identified by its canonical strip coordinate tuple:

```
(coil_id, pass_seq, zone_code, meter_pos_mm)
```

Canonical sorting by this 4-tuple ensures deterministic reduction order regardless of network arrival order or shard partitioning.

### 1.2 Telemetry Sample Fields

| Field | Type | Constraints |
|---|---|---|
| `coil_id` | `str` | Non-empty coil identifier (e.g., `SC2611-041`) |
| `pass_seq` | `int` | Non-negative furnace pass sequence |
| `zone_code` | `str` | One of `heating`, `soaking`, `slow_cool` |
| `meter_pos_mm` | `int` | Strip longitudinal position in millimeters (`>= 0`) |
| `sample_epoch_ms` | `int` | Monotonic sensor timestamp in milliseconds |
| `strip_temp_c` | `float` | Measured strip surface temperature in deg C |
| `heat_flux_kw_m2` | `float` | Zone radiant heat flux density (`kW/m^2`) |
| `strip_tension_mpa` | `float` | Inter-zone strip tension (`MPa`) |
| `residual_stress_mpa` | `float` | Estimated longitudinal residual stress (`MPa`) |
| `sample_weight` | `float` | Integration weight (`>= 0.0`); forced to `0.0` for dummy gaps |
| `is_dummy_gap` | `bool` | Explicit dummy leader strip or weld-gap marker |
| `recipe_rev` | `int` | Annealing recipe revision (`>= 1`) |

### 1.3 Dummy-Strip & Sentinel Rules

- Samples with `is_dummy_gap=True`, `strip_temp_c <= -9000.0`, non-finite floats (`NaN` / `Inf`), or `sample_weight <= 0.0` are masked to zero contribution (`effective_weight = 0.0`, all masked numerics replaced with `0.0` before arithmetic).
- Masked slots must not change active sample count, total active weight, weighted mean, weighted variance, heat-flux integral, or tension gradient updates.

### 1.4 Future-Window Guard

- When slicing a micro-batch with `cutoff_epoch_ms` and `max_pass_seq`, any sample with `sample_epoch_ms > cutoff_epoch_ms` or `pass_seq > max_pass_seq` is quarantined out of the slice and recorded in `rejected_future_count`.

## 2. Numerical Equivalence & Stability Requirements

1. **Order & Batch-Size Equivalence**:
   - Single-item streaming reduction, micro-batch slicing (`batch_size=1, 3, 8, 32`), full-batch reduction, arbitrary input permutation, and multi-shard pair merge must match within `abs_tol=1e-11`, `rel_tol=1e-10`.
   - Reduction accumulators use canonical coordinate sorting combined with high-precision decimal fixed-exponent summation (`Decimal` with 50-digit context) for order-insensitive sums.
2. **Large-Offset Cancellation Protection**:
   - All variance and second-moment accumulations shift temperatures and flux readings relative to the active slice anchor (`x - anchor`) using two-pass shifted residuals before squaring, preserving precision even at `1e9 + delta` magnitudes.
3. **Extreme-Scale Overflow/Underflow Protection**:
   - Vector L2 norms and squared residual scaling factor out `max_abs = max(|v_i|)` prior to squaring (`max_abs * sqrt(sum((v_i / max_abs)^2))`) so inputs near `1e155` or `1e-160` never overflow to `inf` or underflow to `0.0`.
4. **Zero-Variance & Empty-Bucket Guard**:
   - When total active weight is below `min_active_weight` (`1e-12`) or variance/span is zero, normalized residuals and variance ratios return `0.0` cleanly without raising `ZeroDivisionError` or producing `NaN`.

## 3. Concurrency, Idempotency & Rollback Contracts

- **SQLite WAL Store**: Uses `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `BEGIN IMMEDIATE` write transactions.
- **Optimistic Concurrency**: `commit_coil_shard` checks `expected_lock_rev` against stored `lock_rev`; mismatches raise `OptimisticLockConflict` without partial writes.
- **Idempotency**: Duplicate `idempotency_key` submissions return the recorded commit result (`deduplicated=True`) without mutating accumulators or incrementing `lock_rev`.
- **Late-Shard Retraction**: `retract_coil_shard` marks the target journal entry `RETRACTED` and deterministically recomputes coil state from active remaining shards.
- **Cross-Module Recipe Rollback**: Rolling back to `target_recipe_rev` invalidates newer revisions in the WAL store, clears/isolates stale revision states in the tension accumulator loop, and updates the active revision fence in `strip_bias_fence`.
