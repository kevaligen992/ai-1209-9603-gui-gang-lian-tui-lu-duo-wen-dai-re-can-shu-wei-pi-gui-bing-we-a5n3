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
PYTHONPATH=src python3 -m anneal_zone_batch.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m anneal_zone_batch.cli serve --host 0.0.0.0 --port 8000
```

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

- `GET /healthz`: Liveness and active recipe revision status.
- `GET /routes`: Registered endpoint inventory.
- `POST /api/v1/batches/reduce`: Reduce a batch of strip telemetry samples into conditioned zone heat-flux statistics.
- `POST /api/v1/coils/commit`: Commit a shard update to SQLite WAL with optimistic lock and idempotency checks.
- `POST /api/v1/coils/retract`: Retract a previously committed shard and recompute coil snapshot state.
- `POST /api/v1/recipes/rollback`: Roll back active annealing recipe revision across tension accumulator, bias fence, and WAL snapshot store.
- `GET /api/v1/parity`: Execute and report multi-mode parity verification diagnostics.

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18362` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18362/healthz
docker compose down --remove-orphans -v
```
