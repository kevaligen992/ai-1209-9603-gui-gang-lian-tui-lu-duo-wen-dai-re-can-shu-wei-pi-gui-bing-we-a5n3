"""Integration tests for CLI commands, coordinator rollback, and HTTP API routes."""

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from anneal_zone_batch.anneal_parity_check import generate_coil_telemetry
from anneal_zone_batch.cli import main as cli_main
from anneal_zone_batch.coordinator import AnnealBatchCoordinator
from anneal_zone_batch.http_api import AnnealHttpRouter, make_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = AnnealBatchCoordinator(db_path=":memory:")
        self.router = AnnealHttpRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def _sample_dicts(self, count: int = 9, recipe_rev: int = 1) -> list[dict]:
        samples = generate_coil_telemetry(count, seed=31, recipe_rev=recipe_rev, dummy_ratio=0.0)
        return [
            {
                "coil_id": s.coil_id,
                "pass_seq": s.pass_seq,
                "zone_code": s.zone_code,
                "meter_pos_mm": s.meter_pos_mm,
                "sample_epoch_ms": s.sample_epoch_ms,
                "strip_temp_c": s.strip_temp_c,
                "heat_flux_kw_m2": s.heat_flux_kw_m2,
                "strip_tension_mpa": s.strip_tension_mpa,
                "residual_stress_mpa": s.residual_stress_mpa,
                "sample_weight": s.sample_weight,
                "is_dummy_gap": s.is_dummy_gap,
                "recipe_rev": s.recipe_rev,
            }
            for s in samples
        ]

    def test_http_healthz_routes_and_404_json(self) -> None:
        code, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")

        code_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/batches/reduce", paths)
        self.assertIn("/api/v1/coils/commit", paths)

        code_404, err = self.router.dispatch("GET", "/unknown/endpoint")
        self.assertEqual(code_404, 404)
        self.assertEqual(err["error"], "not_found")

    def test_http_reduce_and_parity_endpoints(self) -> None:
        code, reduced = self.router.dispatch(
            "POST",
            "/api/v1/batches/reduce",
            {"records": self._sample_dicts(9), "micro_batch_size": 3},
        )
        self.assertEqual(code, 200)
        self.assertEqual(reduced["total_active"], 9)
        self.assertEqual(reduced["slice_count"], 3)

        p_code, parity = self.router.dispatch("GET", "/api/v1/parity")
        self.assertEqual(p_code, 200)
        self.assertTrue(parity["passed"])

    def test_http_commit_retract_and_cross_module_rollback(self) -> None:
        recs_v1 = self._sample_dicts(9, recipe_rev=1)
        c1, res1 = self.router.dispatch(
            "POST",
            "/api/v1/coils/commit",
            {
                "coil_id": "SC-HTTP-1",
                "shard_id": "sh-1",
                "idempotency_key": "http-k1",
                "expected_lock_rev": 0,
                "records": recs_v1,
            },
        )
        self.assertEqual(c1, 200)
        self.assertEqual(res1["lock_rev"], 1)

        c_act, _ = self.router.dispatch("POST", "/api/v1/recipes/activate", {"recipe_rev": 2})
        self.assertEqual(c_act, 200)

        recs_v2 = self._sample_dicts(9, recipe_rev=2)
        c2, res2 = self.router.dispatch(
            "POST",
            "/api/v1/coils/commit",
            {
                "coil_id": "SC-HTTP-1",
                "shard_id": "sh-2",
                "idempotency_key": "http-k2",
                "expected_lock_rev": 1,
                "records": recs_v2,
            },
        )
        self.assertEqual(c2, 200)
        self.assertEqual(res2["lock_rev"], 2)

        c_rb, rb = self.router.dispatch("POST", "/api/v1/recipes/rollback", {"target_recipe_rev": 1})
        self.assertEqual(c_rb, 200)
        self.assertEqual(rb["target_recipe_rev"], 1)
        self.assertIn(2, rb["loop_purged_revs"])
        self.assertIn(2, rb["fence_retired_revs"])

        c_stale, _ = self.router.dispatch(
            "POST",
            "/api/v1/coils/commit",
            {
                "coil_id": "SC-HTTP-1",
                "shard_id": "sh-3",
                "idempotency_key": "http-k3",
                "expected_lock_rev": 3,
                "records": recs_v2,
            },
        )
        self.assertEqual(c_stale, 409)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = make_http_server("127.0.0.1", 0, self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=1.0)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for argv in (["demo", "--items", "24"], ["bench", "--items", "120"], ["fault-replay"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIn("command", parsed)

    def test_http_retract_shard_updates_lock_rev(self) -> None:
        recs = self._sample_dicts(6, recipe_rev=1)
        self.router.dispatch(
            "POST",
            "/api/v1/coils/commit",
            {
                "coil_id": "SC-HTTP-RET",
                "shard_id": "sh-ret-1",
                "idempotency_key": "ret-k1",
                "expected_lock_rev": 0,
                "records": recs,
            },
        )
        code, ret = self.router.dispatch(
            "POST",
            "/api/v1/coils/retract",
            {
                "coil_id": "SC-HTTP-RET",
                "shard_id": "sh-ret-1",
                "expected_lock_rev": 1,
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(ret["retracted"])
        self.assertEqual(ret["new_lock_rev"], 2)
