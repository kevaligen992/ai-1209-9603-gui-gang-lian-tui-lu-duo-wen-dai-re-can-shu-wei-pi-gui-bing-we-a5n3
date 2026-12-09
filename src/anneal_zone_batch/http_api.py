"""Standard-library ThreadingHTTPServer REST API for anneal_zone_batch."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Tuple
from urllib.parse import urlparse

from anneal_zone_batch.coil_snapshot_wal.contracts import OptimisticLockConflict, RecipeNotFoundError, WalStoreError
from anneal_zone_batch.furnace_strip_feed.contracts import StripFeedError
from anneal_zone_batch.strip_bias_fence.contracts import StaleRecipeFenceError

from .coordinator import AnnealBatchCoordinator


class AnnealHttpRouter:
    """In-process HTTP dispatcher backing both ThreadingHTTPServer and direct unit tests."""

    def __init__(self, coordinator: AnnealBatchCoordinator) -> None:
        self._coord = coordinator
        self._route_table: Tuple[Tuple[str, str, Callable[[Dict[str, Any]], Tuple[int, Dict[str, Any]]]], ...] = (
            ("GET", "/healthz", self._handle_healthz),
            ("GET", "/routes", self._handle_routes),
            ("GET", "/api/v1/parity", self._handle_parity),
            ("POST", "/api/v1/batches/reduce", self._handle_reduce),
            ("POST", "/api/v1/coils/commit", self._handle_commit),
            ("POST", "/api/v1/coils/retract", self._handle_retract),
            ("POST", "/api/v1/recipes/activate", self._handle_activate_recipe),
            ("POST", "/api/v1/recipes/rollback", self._handle_rollback_recipe),
        )

    def routes_inventory(self) -> list[Dict[str, str]]:
        return [{"method": method, "path": path} for method, path, _ in self._route_table]

    def dispatch(self, method: str, raw_path: str, payload: Dict[str, Any] | None = None) -> Tuple[int, Dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        upper_method = method.upper()
        body = payload or {}

        for r_method, r_path, handler in self._route_table:
            if upper_method == r_method and path == r_path:
                try:
                    return handler(body)
                except (OptimisticLockConflict, StaleRecipeFenceError) as exc:
                    return 409, {"error": "conflict", "detail": str(exc)}
                except (StripFeedError, RecipeNotFoundError, WalStoreError, ValueError, KeyError, TypeError) as exc:
                    return 400, {"error": "bad_request", "detail": str(exc)}

        return 404, {"error": "not_found", "method": upper_method, "path": path}

    def _handle_healthz(self, _body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return 200, self._coord.status_summary()

    def _handle_routes(self, _body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return 200, {"routes": self.routes_inventory()}

    def _handle_parity(self, _body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return 200, self._coord.run_parity_check(num_items=36)

    def _handle_reduce(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        records = body.get("records")
        if not isinstance(records, list):
            raise ValueError("records must be a JSON array")
        micro_batch_size = body.get("micro_batch_size")
        cutoff_epoch_ms = body.get("cutoff_epoch_ms")
        result = self._coord.reduce_records(
            records=records,
            micro_batch_size=int(micro_batch_size) if micro_batch_size is not None else None,
            cutoff_epoch_ms=int(cutoff_epoch_ms) if cutoff_epoch_ms is not None else None,
            use_spike_fence=bool(body.get("use_spike_fence", True)),
        )
        return 200, result

    def _handle_commit(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        coil_id = str(body["coil_id"])
        shard_id = str(body["shard_id"])
        idempotency_key = str(body["idempotency_key"])
        expected_lock_rev = int(body.get("expected_lock_rev", 0))
        records = body.get("records")
        if not isinstance(records, list):
            raise ValueError("records must be a JSON array")
        cutoff = body.get("cutoff_epoch_ms")
        result = self._coord.commit_coil_batch(
            coil_id=coil_id,
            shard_id=shard_id,
            idempotency_key=idempotency_key,
            expected_lock_rev=expected_lock_rev,
            records=records,
            cutoff_epoch_ms=int(cutoff) if cutoff is not None else None,
        )
        return 200, result

    def _handle_retract(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        coil_id = str(body["coil_id"])
        shard_id = str(body["shard_id"])
        expected_lock_rev = int(body["expected_lock_rev"])
        return 200, self._coord.retract_coil_shard(coil_id, shard_id, expected_lock_rev)

    def _handle_activate_recipe(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        recipe_rev = int(body["recipe_rev"])
        return 200, self._coord.activate_recipe(
            recipe_rev=recipe_rev,
            heating_target_c=float(body.get("heating_target_c", 820.0)),
            soaking_target_c=float(body.get("soaking_target_c", 850.0)),
            slow_cool_target_c=float(body.get("slow_cool_target_c", 610.0)),
            nominal_tension_mpa=float(body.get("nominal_tension_mpa", 24.0)),
        )

    def _handle_rollback_recipe(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        target_rev = int(body["target_recipe_rev"])
        return 200, self._coord.rollback_recipe(target_rev)


def make_http_server(
    host: str,
    port: int,
    coordinator: AnnealBatchCoordinator,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer wired to AnnealHttpRouter."""
    router = AnnealHttpRouter(coordinator)

    class _AnnealHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status_code: int, body: Dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            code, body = router.dispatch("GET", self.path)
            self._send_json(code, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": "invalid_json", "detail": str(exc)})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "invalid_json", "detail": "body must be a JSON object"})
                return
            code, body = router.dispatch("POST", self.path, payload)
            self._send_json(code, body)

    return ThreadingHTTPServer((host, port), _AnnealHandler)
