> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Anneal Zone Batch (`anneal_zone_batch`)

Cold-rolled silicon steel continuous annealing furnace multi-zone thermal parameter micro-batch aggregation and steady-state verification engine, implemented purely with the Python 3.11 standard library.

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m anneal_zone_batch.cli demo
PYTHONPATH=src python3 -m anneal_zone_batch.cli bench --items 400
PYTHONPATH=src python3 -m anneal_zone_batch.cli scale-budget --items 200
PYTHONPATH=src python3 -m anneal_zone_batch.cli version-replay
PYTHONPATH=src python3 -m anneal_zone_batch.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m anneal_zone_batch.cli serve --host 0.0.0.0 --port 8000
```

`scale-budget` verifies the field scaling contract: with measurement points multiplied by 4,
elapsed time stays within an 8× ratio and tracemalloc peak memory within a 4× ratio.
`version-replay` (alias `lifecycle`/`replay`) replays the full recipe-switch narrative on a
temporary file DB with real coordinator restarts and threaded concurrent switch/report traffic.

## Overview

In a continuous annealing line (CAL) processing grain-oriented and non-oriented silicon steel coils, strip telemetry arrives asynchronously across three furnace zones:

- `heating` (RTF / direct-fired heating zone)
- `soaking` (high-temperature grain-growth soaking zone)
- `slow_cool` (controlled gas-jet slow cooling zone)

The pipeline aligns micro-batch feature reduction, residual stress parameter accumulation, dummy-strip / weld-gap masking, drift gating, and SQLite WAL recipe snapshot persistence so that single-strip updates, micro-batches, full-coil batches, reordered shards, and padded slices yield identical numerical results.

## Subsystems

1. `furnace_strip_feed`: Strip coil telemetry intake, future-window timestamp cutoff filtering, weld-gap dummy padding classification, and micro-batch slicing.
2. `thermal_pad_filter`: Zone temperature anchor centralization, dummy-strip zero-contribution masking, scale-normalized variance/flux conditioning, and degenerate bucket protection.
3. `zone_heat_reducer`: Deterministic cross-zone heat-flux and residual stress feature reduction with canonical strip-coordinate ordering, decimal-backed split accumulation, and shard retraction.
4. `tension_accum_loop`: Strip tension parameter step updates, scaled L2 gradient norm capping, thermal decay, and recipe-version state isolation.
5. `strip_bias_fence`: Robust median-deviation thermocouple spike isolation, cross-coil drift threshold gate, and stale recipe revision blocking.
6. `coil_snapshot_wal`: SQLite WAL (`PRAGMA journal_mode=WAL`) snapshot store with `BEGIN IMMEDIATE` optimistic locking, idempotency deduplication, late-shard retraction, and cross-module recipe rollback.
7. `anneal_parity_check`: Single/micro/full/shuffled/padded numerical equivalence verifier and linear-scaling memory/time benchmark probe.

## HTTP Endpoints

- `GET /healthz`: Liveness and active recipe revision status (including restored ledger step count/vector).
- `GET /routes`: Registered endpoint inventory.
- `GET /api/v1/coils`: Coil entry bindings with current WAL snapshots.
- `GET /api/v1/parity`: Execute and report multi-mode parity verification diagnostics.
- `POST /api/v1/batches/reduce`: Reduce a batch of strip telemetry samples into conditioned zone heat-flux statistics.
- `POST /api/v1/coils/commit`: Commit a shard update to SQLite WAL with optimistic lock and idempotency checks. Coils bound at entry to a superseded recipe are routed to their pinned entry revision.
- `POST /api/v1/coils/retract`: Retract a previously committed shard and recompute coil snapshot state.
- `POST /api/v1/coils/enter` (`/bind`, `/entry`): Register a coil's immutable furnace-entry recipe binding.
- `POST /api/v1/coils/reconcile` (`/ledger`): Replay committed shard envelopes and reconcile the tension ledger against the cumulative/full-coil steady-state check.
- `POST /api/v1/coils/parity` (`/trial-parity`): Verify same-coil out-of-order batches against one full-coil trial.
- `POST /api/v1/recipes/adjudicate` (`/readiness`): Assess per-zone valid measurement coverage in a trial and rule per coil `PIN_ENTRY_RECIPE` / `SWITCH_TO_NEW_RECIPE` / `BLOCKED_COVERAGE`.
- `POST /api/v1/recipes/activate`: Register/promote a recipe revision; optionally run the trial coverage gate first (`trial_records`, `coil_roster`).
- `POST /api/v1/recipes/rollback`: Roll back active annealing recipe revision across tension accumulator, bias fence, and WAL snapshot store.
- `POST /api/v1/scale-budget` (`/scale-check`): Fourfold-point time (≤8×) and peak-memory (≤4×) budget probe.

## Recipe Switch Lifecycle Guarantees

1. **Coil-level recipe affinity**: every coil's first commit (or explicit `/coils/enter`) records
   `coil_entry_registry.entry_recipe_rev`. While a newer revision is globally active, supplementary
   reports for an in-furnace coil whose payload carries that entry revision are admitted through the
   pinned path — fence, tension accumulator, and WAL all isolate the entry revision; the WAL relaxed
   gate only accepts a pinned rev that is registered and not `ROLLED_BACK`.
2. **Activation adjudication**: a target revision is activation-ready only when all three zones have
   enough effective (non-masked, finite, positive-weight) trial points. In-furnace coils keep their
   entry recipe; waiting coils are switchable only when coverage is complete; incomplete trials
   block activation and mark waiting coils `BLOCKED_COVERAGE`.
3. **Restart reconciliation**: the coordinator rebuilds fence rolled-back state and per-revision
   tension ledger tails from the WAL journal on construction. Each committed shard persists its
   exact Decimal moment envelope and admission verdict, so `coils/reconcile` reproduces cumulative
   digests and ledger vectors after rollback and restart.
4. **Concurrency**: a coordinator-wide reentrant lock serializes adjudicate/activate/commit/rollback
   compound sections; the WAL additionally uses `BEGIN IMMEDIATE`, `busy_timeout`, and per-store locks.
5. **Scale budget**: the O(N) pipeline keeps the 4×-points run within 8× time and 4× peak memory.

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18362` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18362/healthz
docker compose down --remove-orphans -v
```
