"""Structured JSON CLI for the blast stove swap recommendation feature engine."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from .checker_schema_bridge.contracts import CyclicFeatureGraphError
from .pipeline import StoveFeaturePipeline
from .stove_contract_vault.contracts import StaleContractSubmissionError


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json_file(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Input JSON file does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m blast_stove_feats.cli",
        description="Blast furnace hot-blast stove feature versioning and fallback CLI",
    )
    parser.add_argument("--db-path", default=None, help="Optional SQLite WAL database path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run nominal multi-schema causal featurization and batch check demo")
    sub.add_parser("degraded", help="Run thermocouple outage, OOD rejection, and empty-slice diagnostics")

    feat_p = sub.add_parser("featurize", help="Featurize a telemetry JSON file with causal cutoffs")
    feat_p.add_argument(
        "--input",
        default=str(_project_root() / "sample_data" / "stove_stream_mixed.json"),
        help="Path to telemetry stream JSON",
    )
    feat_p.add_argument("--decision-ts", default=None, help="Override decision UTC timestamp")
    feat_p.add_argument("--stove-id", default=None, help="Filter target stove_id")
    feat_p.add_argument("--horizon-seconds", type=int, default=None, help="Causal lookback horizon seconds")

    cand_p = sub.add_parser(
        "candidates",
        help="Build and idempotently deliver a multi-stove candidate batch for one decision point",
    )
    cand_p.add_argument(
        "--input",
        default=str(_project_root() / "sample_data" / "stove_candidate_batch.json"),
        help="Path to multi-stove candidate batch JSON",
    )
    cand_p.add_argument("--batch-id", default=None, help="Explicit idempotent batch id (defaults to a deterministic digest)")
    cand_p.add_argument("--decision-ts", default=None, help="Override decision UTC timestamp")
    cand_p.add_argument("--no-persist", action="store_true", help="Compute the batch without booking stoves to the WAL store")

    ctr_p = sub.add_parser("contract", help="Inspect, upgrade, or roll back stove feature contracts")
    ctr_p.add_argument("--action", choices=["inspect", "upgrade", "rollback"], default="inspect")
    ctr_p.add_argument("--expected-version", type=int, default=None)
    ctr_p.add_argument("--target-version", type=int, default=None)
    ctr_p.add_argument("--schema-version", default=None)
    ctr_p.add_argument("--ood-threshold", type=float, default=None)
    ctr_p.add_argument("--updated-by", default="cli_operator")
    ctr_p.add_argument("--note", default="CLI contract update")

    probe_p = sub.add_parser("probe", help="Run offline causal leakage, PSI drift, and slice evaluation probe")
    probe_p.add_argument(
        "--input",
        default=str(_project_root() / "sample_data" / "swap_eval_slices.json"),
        help="Path to evaluation slice JSON",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    pipeline = StoveFeaturePipeline(db_path=args.db_path)

    try:
        if args.command == "demo":
            result = pipeline.run_demo()
            print(json.dumps({"status": "ok", "command": "demo", "result": result}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "degraded":
            result = pipeline.run_degraded()
            print(json.dumps({"status": "ok", "command": "degraded", "result": result}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "featurize":
            raw = _load_json_file(args.input)
            ticks = raw.get("ticks") if isinstance(raw.get("ticks"), list) else raw.get("cases", [])
            decision_ts = args.decision_ts or raw.get("decision_ts") or "2026-12-06T08:30:00Z"
            horizon = args.horizon_seconds if args.horizon_seconds is not None else int(raw.get("horizon_seconds", 1800))
            furnace_id = str(raw.get("furnace_id") or "BF2")
            stove_id = args.stove_id or raw.get("stove_id")
            result = pipeline.featurize_stream(
                raw_ticks=ticks,
                decision_ts=decision_ts,
                furnace_id=furnace_id,
                stove_id=stove_id,
                horizon_seconds=horizon,
            )
            print(json.dumps({"status": "ok", "command": "featurize", "result": result}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "candidates":
            raw = _load_json_file(args.input)
            stove_candidates = raw.get("stove_candidates")
            if not isinstance(stove_candidates, list) or not stove_candidates:
                raise ValueError("Candidate batch JSON requires a non-empty 'stove_candidates' list")
            decision_ts = args.decision_ts or raw.get("decision_ts")
            if not decision_ts:
                raise ValueError("Candidate batch JSON requires a 'decision_ts'")
            result = pipeline.build_swap_candidate_batch(
                stove_candidates=stove_candidates,
                decision_ts=decision_ts,
                furnace_id=str(raw.get("furnace_id") or "BF2"),
                horizon_seconds=int(raw.get("horizon_seconds", 1800)),
                batch_id=args.batch_id or raw.get("batch_id"),
                persist=not args.no_persist,
            )
            print(json.dumps({"status": "ok", "command": "candidates", "result": result}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "contract":
            if args.action == "inspect":
                active = pipeline.contract_vault.get_active_contract()
                history = pipeline.contract_vault.list_history()
                payload = {
                    "active": asdict(active),
                    "history_versions": [h.version for h in history],
                    "degraded_db": pipeline.contract_vault.degraded_db,
                    "fallback_reason": pipeline.contract_vault.fallback_reason,
                }
                print(json.dumps({"status": "ok", "command": "contract", "result": payload}, ensure_ascii=False, indent=2))
                return 0

            if args.expected_version is None:
                raise ValueError("--expected-version is required for upgrade and rollback")

            if args.action == "upgrade":
                patch: dict[str, Any] = {}
                if args.schema_version is not None:
                    patch["schema_version"] = args.schema_version
                if args.ood_threshold is not None:
                    patch["ood_energy_threshold"] = args.ood_threshold
                receipt = pipeline.contract_vault.upgrade_contract(
                    expected_version=args.expected_version,
                    patch=patch,
                    updated_by=args.updated_by,
                    note=args.note,
                )
                print(json.dumps({"status": "ok", "command": "contract", "result": asdict(receipt)}, ensure_ascii=False, indent=2))
                return 0

            if args.target_version is None:
                raise ValueError("--target-version is required for rollback")
            receipt = pipeline.contract_vault.rollback_contract(
                expected_version=args.expected_version,
                target_version=args.target_version,
                updated_by=args.updated_by,
                note=args.note,
            )
            print(json.dumps({"status": "ok", "command": "contract", "result": asdict(receipt)}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "probe":
            raw = _load_json_file(args.input)
            report = pipeline.leak_probe.run_probe(
                raw_samples=raw.get("samples") or [],
                reference_features=raw.get("reference_features"),
                explicit_empty_slices=raw.get("explicit_empty_slices") or [],
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "command": "probe",
                        "result": {
                            "overall_status": report.overall_status,
                            "leakage_detected": report.leakage_detected,
                            "causal_violation_ids": list(report.causal_violation_ids),
                            "forbidden_field_hits": report.forbidden_field_hits,
                            "psi_by_feature": report.psi_by_feature,
                            "max_psi": report.max_psi,
                            "drift_alert": report.drift_alert,
                            "slice_reports": [asdict(s) for s in report.slice_reports],
                            "diagnostics": report.diagnostics,
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (FileNotFoundError, ValueError, StaleContractSubmissionError, CyclicFeatureGraphError) as exc:
        print(
            json.dumps(
                {"status": "error", "command": args.command, "error_type": type(exc).__name__, "message": str(exc)},
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1
    finally:
        pipeline.close()


if __name__ == "__main__":
    sys.exit(main())
