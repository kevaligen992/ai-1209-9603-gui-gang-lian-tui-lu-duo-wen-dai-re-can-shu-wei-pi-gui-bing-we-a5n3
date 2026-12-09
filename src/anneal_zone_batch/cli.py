"""CLI entrypoint for anneal_zone_batch diagnostics, benchmarks, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from anneal_zone_batch.anneal_parity_check.service import generate_coil_telemetry

from .coordinator import AnnealBatchCoordinator
from .http_api import make_http_server


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anneal-zone-batch",
        description="Silicon steel continuous annealing multi-zone thermal micro-batch engine",
    )
    parser.add_argument(
        "--db-path",
        default=os.environ.get("ANNEAL_DB_PATH", ":memory:"),
        help="SQLite WAL file path or :memory:",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", aliases=["run"], help="Run end-to-end demo and parity check")
    demo_p.add_argument("--items", type=int, default=36, help="Number of synthetic strip readings")

    bench_p = sub.add_parser("bench", help="Run O(N) scaling and memory benchmark probe")
    bench_p.add_argument("--items", type=int, default=400, help="Largest batch size N to probe")

    budget_p = sub.add_parser(
        "scale-budget",
        aliases=["scale-check", "scale"],
        help="Verify 4x measurement points stay within 8x time and 4x peak-memory caps",
    )
    budget_p.add_argument("--items", type=int, default=200, help="Base measurement point count N")
    budget_p.add_argument("--scale", type=float, default=4.0, help="Point-count multiplier")
    budget_p.add_argument("--time-factor", type=float, default=8.0, help="Allowed elapsed ratio cap")
    budget_p.add_argument("--memory-factor", type=float, default=4.0, help="Allowed peak-memory ratio cap")

    sub.add_parser(
        "version-replay",
        aliases=["lifecycle", "replay"],
        help="Replay recipe switch pinning, coverage adjudication, concurrency, rollback/restart",
    )

    sub.add_parser("fault-replay", aliases=["fuzz"], help="Replay concurrency, mask, and rollback faults")

    serve_p = sub.add_parser("serve", help="Start ThreadingHTTPServer REST API")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def run_demo_payload(coord: AnnealBatchCoordinator, items: int) -> dict:
    samples = generate_coil_telemetry(num_items=items, seed=42, recipe_rev=1)
    reduced = coord.reduce_records(samples, micro_batch_size=8)
    commit_res = coord.commit_coil_batch(
        coil_id="SC2611-DEMO",
        shard_id="shard-demo-01",
        idempotency_key="demo-commit-01",
        expected_lock_rev=0,
        records=samples,
    )
    parity = coord.run_parity_check(num_items=items)
    return {
        "command": "demo",
        "status": coord.status_summary(),
        "reduction_summary": {
            "total_active": reduced["total_active"],
            "total_masked": reduced["total_masked"],
            "reduction_digest": reduced["reduction_digest"],
        },
        "wal_commit": commit_res,
        "parity_passed": parity["passed"],
        "parity_max_abs_diff": parity["max_abs_diff"],
    }


def run_bench_payload(coord: AnnealBatchCoordinator, items: int) -> dict:
    n = max(30, items)
    sizes = (max(10, n // 4), max(20, n // 2), n)
    report = coord.parity.run_scaling_bench(sizes=sizes)
    return {
        "command": "bench",
        "linear_scaling_ok": report.linear_scaling_ok,
        "size_ratio": report.size_ratio_last_to_first,
        "elapsed_ratio": report.elapsed_ratio_last_to_first,
        "peak_memory_kb": report.peak_memory_kb,
        "points": [asdict(pt) for pt in report.points],
    }


def run_scale_budget_payload(coord: AnnealBatchCoordinator, args: argparse.Namespace) -> dict:
    out = coord.run_scale_budget(
        base_items=args.items,
        scale=args.scale,
        time_limit_factor=args.time_factor,
        memory_limit_factor=args.memory_factor,
    )
    out["command"] = "scale-budget"
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_argv)
    explicit_db = any(tok == "--db-path" or tok.startswith("--db-path=") for tok in raw_argv)
    if args.command in ("demo", "run", "fault-replay", "fuzz") and not explicit_db:
        with tempfile.TemporaryDirectory() as tmp_dir:
            iso_coord = AnnealBatchCoordinator(db_path=str(Path(tmp_dir) / "cli_wal.sqlite"))
            try:
                if args.command in ("demo", "run"):
                    out = run_demo_payload(iso_coord, args.items)
                    print(json.dumps(out, ensure_ascii=False, indent=2))
                    return 0 if out["parity_passed"] else 1
                out = iso_coord.run_fault_replay()
                out["command"] = "fault-replay"
                print(json.dumps(out, ensure_ascii=False, indent=2))
                return 0 if out["all_passed"] else 1
            finally:
                iso_coord.close()
    coord = AnnealBatchCoordinator(db_path=args.db_path)
    try:
        if args.command in ("demo", "run"):
            out = run_demo_payload(coord, args.items)
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if out["parity_passed"] else 1
        if args.command == "bench":
            out = run_bench_payload(coord, args.items)
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if out["linear_scaling_ok"] else 1
        if args.command in ("scale-budget", "scale-check", "scale"):
            out = run_scale_budget_payload(coord, args)
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if out["within_budget"] else 1
        if args.command in ("version-replay", "lifecycle", "replay"):
            out = coord.run_version_lifecycle_replay()
            out["command"] = "version-replay"
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if out.get("all_passed") else 1
        if args.command in ("fault-replay", "fuzz"):
            out = coord.run_fault_replay()
            out["command"] = "fault-replay"
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if out["all_passed"] else 1
        if args.command == "serve":
            server = make_http_server(args.host, args.port, coord)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
    finally:
        coord.close()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
