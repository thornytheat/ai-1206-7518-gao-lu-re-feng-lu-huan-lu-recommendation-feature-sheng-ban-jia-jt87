"""Pure stdlib ThreadingHTTPServer JSON API for blast stove swap features."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any
from urllib.parse import urlparse, parse_qs as urllib_parse_qs

from .checker_schema_bridge.contracts import CyclicFeatureGraphError, UnsupportedSchemaVersionError
from .pipeline import StoveFeaturePipeline
from .stove_contract_vault.contracts import StaleContractSubmissionError
from .stove_stream_guard.contracts import CausalTimestampError
from .stove_wal_db import utc_now_iso
from .swap_candidate_batch import EligibilityPolicy


ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness probe with active contract version and config_hash"},
    {"method": "GET", "path": "/routes", "summary": "List all HTTP endpoints and CLI subcommands"},
    {"method": "GET", "path": "/api/v1/stoves/baselines", "summary": "Read historical stove baseline priors"},
    {"method": "GET", "path": "/api/v1/contract", "summary": "Inspect active stove contract and version history"},
    {"method": "GET", "path": "/api/v1/audit/chain", "summary": "Fetch and verify SHA-256 provenance audit chain"},
    {"method": "POST", "path": "/api/v1/features/build", "summary": "Run causal guard, migration, outage fallback, Welford, packing, and audit"},
    {"method": "POST", "path": "/api/v1/features/candidate-batch", "summary": "Build and idempotently deliver one decision point's multi-stove candidates under one contract"},
    {"method": "GET", "path": "/api/v1/features/candidate-batch", "summary": "Fetch a previously delivered candidate batch by batch_id"},
    {"method": "POST", "path": "/api/v1/features/batch-check", "summary": "Verify batch=1 vs padded batch=N invariance"},
    {"method": "POST", "path": "/api/v1/schema/migrate", "summary": "Migrate v1/v2/v3 record and validate derived feature DAG"},
    {"method": "POST", "path": "/api/v1/contract/upgrade", "summary": "Optimistic-locked WAL contract upgrade and cache invalidation"},
    {"method": "POST", "path": "/api/v1/contract/rollback", "summary": "Optimistic-locked WAL contract rollback and cache invalidation"},
    {"method": "POST", "path": "/api/v1/probe/evaluate", "summary": "Run offline causal leakage, PSI drift, and safe slice metrics"},
    {"method": "POST", "path": "/api/v1/audit/export", "summary": "Atomic temp-file fsync + os.replace JSON audit export"},
]


class InvalidRequestError(ValueError):
    """Raised when an HTTP request body or parameter violates API input contracts."""


class BlastStoveServerState:
    """Thread-safe holder around the shared StoveFeaturePipeline."""

    def __init__(self, pipeline: StoveFeaturePipeline, export_dir: str | Path | None = None) -> None:
        self.pipeline = pipeline
        self.lock = threading.Lock()
        self.export_dir = Path(export_dir or os.environ.get("BLAST_STOVE_EXPORT_DIR") or "/tmp/blast_stove_exports")


def _make_handler(state: BlastStoveServerState) -> type[BaseHTTPRequestHandler]:
    class BlastStoveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Service", "blast_stove_feats")
            self.end_headers()
            self.wfile.write(raw)

        def _ok(self, payload: dict[str, Any], status_code: int = HTTPStatus.OK) -> None:
            self._send_json(
                status_code,
                {
                    "status": "ok",
                    "service": "blast_stove_feats",
                    "timestamp_utc": utc_now_iso(),
                    "payload": payload,
                },
            )

        def _fail(self, status_code: int, error_code: str, message: str) -> None:
            self._send_json(
                status_code,
                {
                    "status": "error",
                    "service": "blast_stove_feats",
                    "timestamp_utc": utc_now_iso(),
                    "error_code": error_code,
                    "message": message,
                },
            )

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise InvalidRequestError("Missing Content-Length header")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise InvalidRequestError(f"Invalid Content-Length: {raw_len!r}") from exc
            if length <= 0 or length > 2 * 1024 * 1024:
                raise InvalidRequestError(f"Invalid payload length: {length}")
            body_bytes = self.rfile.read(length)
            try:
                parsed = json.loads(body_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise InvalidRequestError(f"Malformed JSON body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise InvalidRequestError("JSON request body must be an object")
            return parsed

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            try:
                if path == "/healthz":
                    with state.lock:
                        active = state.pipeline.contract_vault.get_active_contract()
                        chain = state.pipeline.auditor.verify_chain()
                    self._ok(
                        {
                            "healthy": True,
                            "active_contract_version": active.version,
                            "schema_version": active.schema_version,
                            "config_hash": active.config_hash,
                            "degraded_db": state.pipeline.contract_vault.degraded_db,
                            "audit_chain_valid": chain.valid,
                        }
                    )
                    return

                if path == "/routes":
                    self._ok(
                        {
                            "http_routes": ROUTE_CATALOG,
                            "cli_subcommands": ["demo", "degraded", "featurize", "candidates", "contract", "probe"],
                        }
                    )
                    return

                if path == "/api/v1/stoves/baselines":
                    with state.lock:
                        baselines = dict(state.pipeline.baselines_data)
                    self._ok({"baselines": baselines})
                    return

                if path == "/api/v1/contract":
                    with state.lock:
                        active = state.pipeline.contract_vault.get_active_contract()
                        history = state.pipeline.contract_vault.list_history()
                    self._ok(
                        {
                            "active": asdict(active),
                            "history": [asdict(h) for h in history],
                            "degraded_db": state.pipeline.contract_vault.degraded_db,
                            "fallback_reason": state.pipeline.contract_vault.fallback_reason,
                        }
                    )
                    return

                if path == "/api/v1/audit/chain":
                    with state.lock:
                        entries = state.pipeline.auditor.list_entries()
                        report = state.pipeline.auditor.verify_chain(entries)
                        active = state.pipeline.contract_vault.get_active_contract()
                        summary = state.pipeline.auditor.summarize_provenance(active.config_hash)
                    self._ok(
                        {
                            "verification": asdict(report),
                            "summary": summary,
                            "entries": [entry.to_dict() for entry in entries],
                        }
                    )
                    return

                if path == "/api/v1/features/candidate-batch":
                    query = urllib_parse_qs(urlparse(self.path).query)
                    batch_id = (query.get("batch_id") or [None])[0]
                    if not batch_id:
                        raise InvalidRequestError("Query parameter 'batch_id' is required")
                    with state.lock:
                        delivered = state.pipeline.fetch_swap_candidate_batch(batch_id)
                    if delivered is None:
                        self._fail(HTTPStatus.NOT_FOUND, "BATCH_NOT_FOUND", f"No delivered batch: {batch_id}")
                        return
                    self._ok(delivered)
                    return

                self._fail(HTTPStatus.NOT_FOUND, "ROUTE_NOT_FOUND", f"Unknown GET path: {path}")
            except Exception as exc:
                self._fail(HTTPStatus.INTERNAL_SERVER_ERROR, "INTERNAL_ERROR", str(exc))

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()

                if path == "/api/v1/features/build":
                    ticks = body.get("ticks")
                    decision_ts = body.get("decision_ts")
                    if not isinstance(ticks, list) or decision_ts is None:
                        raise InvalidRequestError("Fields 'ticks' (list) and 'decision_ts' are required")
                    horizon = int(body.get("horizon_seconds", 1800))
                    furnace_id = str(body.get("furnace_id") or "BF2")
                    stove_id = str(body["stove_id"]) if body.get("stove_id") is not None else None
                    with state.lock:
                        result = state.pipeline.featurize_stream(
                            raw_ticks=ticks,
                            decision_ts=decision_ts,
                            furnace_id=furnace_id,
                            stove_id=stove_id,
                            horizon_seconds=horizon,
                        )
                    self._ok(result)
                    return

                if path == "/api/v1/features/candidate-batch":
                    decision_ts = body.get("decision_ts")
                    stove_candidates = body.get("stove_candidates")
                    if decision_ts is None or not isinstance(stove_candidates, list) or not stove_candidates:
                        raise InvalidRequestError(
                            "Fields 'decision_ts' and non-empty 'stove_candidates' list are required"
                        )
                    for item in stove_candidates:
                        if not isinstance(item, dict) or not str(item.get("stove_id") or "").strip():
                            raise InvalidRequestError("Each stove candidate needs a non-empty 'stove_id'")
                        if not isinstance(item.get("ticks"), list):
                            raise InvalidRequestError("Each stove candidate needs a 'ticks' list")
                    policy = None
                    if body.get("eligibility_policy") is not None:
                        if not isinstance(body["eligibility_policy"], dict):
                            raise InvalidRequestError("'eligibility_policy' must be an object when provided")
                        policy = EligibilityPolicy.from_mapping(body["eligibility_policy"])
                    persist = bool(body.get("persist", True))
                    with state.lock:
                        batch = state.pipeline.build_swap_candidate_batch(
                            stove_candidates=stove_candidates,
                            decision_ts=decision_ts,
                            furnace_id=str(body.get("furnace_id") or "BF2"),
                            horizon_seconds=int(body.get("horizon_seconds", 1800)),
                            batch_id=str(body["batch_id"]) if body.get("batch_id") else None,
                            policy=policy,
                            persist=persist,
                        )
                    self._ok(batch)
                    return

                if path == "/api/v1/features/batch-check":
                    samples = body.get("samples")
                    if not isinstance(samples, list):
                        raise InvalidRequestError("Field 'samples' (list) is required")
                    poison = float(body.get("poison_pad_value", 999999.0))
                    with state.lock:
                        check = state.pipeline.batch_packer.verify_batch_invariance(
                            samples,
                            poison_pad_value=poison,
                        )
                    self._ok(check)
                    return

                if path == "/api/v1/schema/migrate":
                    record = body.get("record")
                    if not isinstance(record, dict):
                        raise InvalidRequestError("Field 'record' (object) is required")
                    derived_dag = body.get("derived_dag")
                    if derived_dag is not None and not isinstance(derived_dag, list):
                        raise InvalidRequestError("Field 'derived_dag' must be a list when provided")
                    with state.lock:
                        active = state.pipeline.contract_vault.get_active_contract()
                        frame = state.pipeline.schema_bridge.migrate_record(
                            raw_record=record,
                            config_hash=active.config_hash,
                            binning_edges=active.binning_edges,
                            derived_dag=derived_dag if derived_dag is not None else active.derived_dag,
                        )
                    self._ok(asdict(frame))
                    return

                if path == "/api/v1/contract/upgrade":
                    if "expected_version" not in body or not isinstance(body["expected_version"], int):
                        raise InvalidRequestError("Integer 'expected_version' is required")
                    patch = body.get("patch")
                    if not isinstance(patch, dict):
                        raise InvalidRequestError("Object 'patch' is required")
                    with state.lock:
                        receipt = state.pipeline.contract_vault.upgrade_contract(
                            expected_version=body["expected_version"],
                            patch=patch,
                            updated_by=str(body.get("updated_by") or "api_operator"),
                            note=str(body.get("note") or "API contract upgrade"),
                        )
                    self._ok(asdict(receipt))
                    return

                if path == "/api/v1/contract/rollback":
                    if "expected_version" not in body or not isinstance(body["expected_version"], int):
                        raise InvalidRequestError("Integer 'expected_version' is required")
                    if "target_version" not in body or not isinstance(body["target_version"], int):
                        raise InvalidRequestError("Integer 'target_version' is required")
                    with state.lock:
                        receipt = state.pipeline.contract_vault.rollback_contract(
                            expected_version=body["expected_version"],
                            target_version=body["target_version"],
                            updated_by=str(body.get("updated_by") or "api_operator"),
                            note=str(body.get("note") or "API contract rollback"),
                        )
                    self._ok(asdict(receipt))
                    return

                if path == "/api/v1/probe/evaluate":
                    samples = body.get("samples")
                    if not isinstance(samples, list):
                        raise InvalidRequestError("Field 'samples' (list) is required")
                    ref_feats = body.get("reference_features")
                    empty_slices = body.get("explicit_empty_slices") or []
                    with state.lock:
                        report = state.pipeline.leak_probe.run_probe(
                            raw_samples=samples,
                            reference_features=ref_feats,
                            explicit_empty_slices=empty_slices,
                        )
                    self._ok(
                        {
                            "overall_status": report.overall_status,
                            "leakage_detected": report.leakage_detected,
                            "causal_violation_ids": list(report.causal_violation_ids),
                            "forbidden_field_hits": report.forbidden_field_hits,
                            "psi_by_feature": report.psi_by_feature,
                            "max_psi": report.max_psi,
                            "drift_alert": report.drift_alert,
                            "slice_reports": [asdict(s) for s in report.slice_reports],
                            "diagnostics": report.diagnostics,
                        }
                    )
                    return

                if path == "/api/v1/audit/export":
                    filename = str(body.get("filename") or "hotblast_audit_export.json").strip()
                    if "/" in filename or "\\" in filename or ".." in filename or not filename:
                        raise InvalidRequestError("Field 'filename' must be a safe single filename")
                    target_file = state.export_dir / filename
                    with state.lock:
                        active = state.pipeline.contract_vault.get_active_contract()
                        receipt = state.pipeline.auditor.export_atomic_json(target_file, active.config_hash)
                    self._ok(asdict(receipt))
                    return

                self._fail(HTTPStatus.NOT_FOUND, "ROUTE_NOT_FOUND", f"Unknown POST path: {path}")
            except (
                InvalidRequestError,
                CausalTimestampError,
                UnsupportedSchemaVersionError,
                CyclicFeatureGraphError,
                StaleContractSubmissionError,
                ValueError,
                TypeError,
            ) as exc:
                self._fail(HTTPStatus.BAD_REQUEST, "BAD_REQUEST", str(exc))
            except Exception as exc:
                self._fail(HTTPStatus.INTERNAL_SERVER_ERROR, "INTERNAL_ERROR", str(exc))

    return BlastStoveHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | Path | None = None,
    export_dir: str | Path | None = None,
) -> tuple[ThreadingHTTPServer, BlastStoveServerState]:
    """Build configured ThreadingHTTPServer and backing pipeline state."""
    pipeline = StoveFeaturePipeline(db_path=db_path)
    state = BlastStoveServerState(pipeline=pipeline, export_dir=export_dir)
    handler_cls = _make_handler(state)
    server = ThreadingHTTPServer((host, port), handler_cls)
    return server, state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blast stove feature HTTP server")
    parser.add_argument("--host", default=os.environ.get("BLAST_STOVE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("BLAST_STOVE_PORT", "8000")))
    parser.add_argument("--db-path", default=os.environ.get("BLAST_STOVE_DB_PATH"))
    parser.add_argument("--export-dir", default=os.environ.get("BLAST_STOVE_EXPORT_DIR"))
    args = parser.parse_args(argv)

    server, state = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db_path,
        export_dir=args.export_dir,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.pipeline.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
