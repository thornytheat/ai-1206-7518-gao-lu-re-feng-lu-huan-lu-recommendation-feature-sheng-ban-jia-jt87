"""End-to-end blast stove swap recommendation feature pipeline orchestrating all 8 subpackages."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .blast_welford_stat.service import BlastWelfordScaler
from .checker_schema_bridge.service import CheckerSchemaBridge
from .hotblast_feat_audit.service import HotblastFeatAudit
from .stove_contract_vault.service import StoveContractVault
from .stove_contract_vault.contracts import StoveContractSnapshot
from .stove_leak_probe.service import StoveLeakProbe
from .stove_stream_guard.service import StoveStreamGuard
from .swap_batch_packer.contracts import StoveSequenceSample
from .swap_batch_packer.service import SwapBatchPacker
from .swap_candidate_batch import (
    EligibilityPolicy,
    StoveCandidateRequest,
    SwapCandidateBatchCoordinator,
)
from .thermo_outage_fallback.service import ThermoOutageResolver


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class StoveFeaturePipeline:
    """Coordinates causal stream filtering, schema migration, outage fallback, Welford norm, packing, and audit."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        contract_seed_path: str | Path | None = None,
        baselines_seed_path: str | Path | None = None,
    ) -> None:
        root = _project_root()
        resolved_db = db_path or os.environ.get("BLAST_STOVE_DB_PATH") or "/tmp/blast_stove_feats.sqlite3"
        resolved_contract = contract_seed_path or os.environ.get("BLAST_STOVE_CONFIG_PATH") or (root / "configs" / "stove_contract.json")
        resolved_baselines = baselines_seed_path or os.environ.get("BLAST_STOVE_BASELINES_PATH") or (root / "configs" / "stove_baselines_seed.json")

        self.baselines_data = self._load_json_safe(Path(resolved_baselines), default={})
        self.stream_guard = StoveStreamGuard()
        self.schema_bridge = CheckerSchemaBridge()
        self.welford_scaler = BlastWelfordScaler()
        prior_records = self.baselines_data.get("welford_prior_records") or []
        if prior_records:
            self.welford_scaler.fit(prior_records, freeze=True)

        self.outage_resolver = ThermoOutageResolver(
            stove_baselines=self.baselines_data.get("stove_baselines"),
            phase_defaults=self.baselines_data.get("phase_defaults"),
        )
        self.batch_packer = SwapBatchPacker(feature_dim=4)
        self.auditor = HotblastFeatAudit()
        self.contract_vault = StoveContractVault(
            db_path=resolved_db,
            seed_config_path=resolved_contract,
            bridge=self.schema_bridge,
            resolver=self.outage_resolver,
            auditor=self.auditor,
        )
        self.auditor.bind_db(self.contract_vault.db)
        self.leak_probe = StoveLeakProbe()
        # Per-batch context consumed by the candidate featurizer callback.
        self._batch_decision_ts: str | int | float = ""
        self._batch_furnace_id: str = "BF2"
        self.candidate_coordinator = SwapCandidateBatchCoordinator(
            db=self.contract_vault.db,
            featurizer=self._featurize_candidate_stove,
            contract_change_probe=self.contract_vault.get_active_contract,
        )

    def _load_json_safe(self, path: Path, default: Any) -> Any:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return default

    def close(self) -> None:
        self.contract_vault.close()

    def featurize_stream(
        self,
        raw_ticks: Sequence[Mapping[str, Any]],
        decision_ts: str | int | float,
        furnace_id: str = "BF2",
        stove_id: str | None = None,
        horizon_seconds: int = 1800,
        record_audit: bool = True,
        pinned_contract: StoveContractSnapshot | None = None,
    ) -> dict[str, Any]:
        """Execute full causal feature pipeline on a raw telemetry stream."""
        contract = pinned_contract or self.contract_vault.get_active_contract()
        return self._featurize_one_stove(
            raw_ticks=raw_ticks,
            decision_ts=decision_ts,
            furnace_id=furnace_id,
            stove_id=stove_id,
            horizon_seconds=horizon_seconds,
            record_audit=record_audit,
            contract=contract,
        )

    def _featurize_candidate_stove(
        self,
        request: StoveCandidateRequest,
        pinned_contract: StoveContractSnapshot,
        horizon_seconds: int,
    ) -> dict[str, Any]:
        """Featurize one stove slice inside a pinned-contract multi-stove candidate batch."""
        return self._featurize_one_stove(
            raw_ticks=request.ticks,
            decision_ts=self._batch_decision_ts,
            furnace_id=self._batch_furnace_id,
            stove_id=request.stove_id,
            horizon_seconds=horizon_seconds,
            record_audit=False,
            contract=pinned_contract,
        )

    def _featurize_one_stove(
        self,
        raw_ticks: Sequence[Mapping[str, Any]],
        decision_ts: str | int | float,
        furnace_id: str,
        stove_id: str | None,
        horizon_seconds: int,
        record_audit: bool,
        contract: StoveContractSnapshot,
    ) -> dict[str, Any]:
        """Single-stove feature computation under an explicitly supplied contract snapshot."""
        guard_report = self.stream_guard.filter_causal_stream(
            raw_ticks=raw_ticks,
            decision_ts=decision_ts,
            horizon_seconds=horizon_seconds,
            furnace_id=furnace_id,
            stove_id=stove_id,
        )

        migrated_frames = []
        sequence_vectors: list[tuple[float, ...]] = []
        latest_outage = None
        latest_welford = None

        for tick in guard_report.accepted_ticks:
            raw_for_bridge = {
                "tick_id": tick.tick_id,
                "stove_id": tick.stove_id,
                "furnace_id": tick.furnace_id,
                "phase": tick.phase,
                "schema_version": tick.schema_version,
                "payload": tick.payload,
            }
            migrated = self.schema_bridge.migrate_record(
                raw_record=raw_for_bridge,
                config_hash=contract.config_hash,
                binning_edges=contract.binning_edges,
                derived_dag=contract.derived_dag,
            )
            migrated_frames.append(migrated)

            outage_input = {
                "furnace_id": migrated.furnace_id,
                "stove_id": migrated.stove_id,
                "phase": migrated.phase,
                **migrated.canonical_values,
                **migrated.passthrough_sensors,
            }
            latest_outage = self.outage_resolver.resolve_and_score(
                reading=outage_input,
                config_hash=contract.config_hash,
                proxy_coupling=contract.proxy_coupling,
                calibration_temperature=contract.calibration_temperature,
                ood_energy_threshold=contract.ood_energy_threshold,
                ood_z_norm_limit=contract.ood_z_norm_limit,
            )
            latest_welford = self.welford_scaler.transform(
                latest_outage.resolved_values,
                stove_id=migrated.stove_id,
            )
            sequence_vectors.append(
                (
                    latest_welford.z_scores["dome_temp_c"],
                    latest_welford.z_scores["checker_upper_c"],
                    latest_welford.z_scores["checker_lower_c"],
                    latest_welford.z_scores["blast_pressure_kpa"],
                )
            )

        sample = StoveSequenceSample(
            sample_id=f"{guard_report.stove_id}@{guard_report.decision_ts_utc}",
            stove_id=guard_report.stove_id,
            ticks=tuple(sequence_vectors),
        )
        packed = self.batch_packer.pack_batch([sample])
        packed_frame = packed.frames[0] if packed.frames else None

        feature_payload = {
            "furnace_id": guard_report.furnace_id,
            "stove_id": guard_report.stove_id,
            "decision_ts_utc": guard_report.decision_ts_utc,
            "contract_version": contract.version,
            "schema_version": contract.schema_version,
            "config_hash": contract.config_hash,
            "degraded_db": self.contract_vault.degraded_db,
            "accepted_tick_count": len(guard_report.accepted_ticks),
            "dropped_future_count": guard_report.dropped_future_count,
            "dropped_stale_count": guard_report.dropped_stale_count,
            "stripped_leak_fields": list(guard_report.stripped_leak_fields),
            "causal_digest": guard_report.causal_digest,
            "window_summaries": {k: asdict(v) for k, v in guard_report.window_summaries.items()},
            "latest_derived_features": dict(migrated_frames[-1].derived_features) if migrated_frames else {},
            "latest_binned_features": dict(migrated_frames[-1].binned_features) if migrated_frames else {},
            "outage_resolution": (
                {
                    "resolved_values": latest_outage.resolved_values,
                    "tiers": {ch: det.tier.value for ch, det in latest_outage.channel_details.items()},
                    "effective_confidence": latest_outage.effective_confidence,
                    "calibrated_swap_prob": latest_outage.calibrated_swap_prob,
                    "uncalibrated_swap_prob": latest_outage.uncalibrated_swap_prob,
                    "free_energy": latest_outage.free_energy,
                    "z_norm_distance": latest_outage.z_norm_distance,
                    "ood_rejected": latest_outage.ood_rejected,
                    "reason_codes": list(latest_outage.reason_codes),
                }
                if latest_outage is not None
                else None
            ),
            "welford_z_scores": latest_welford.z_scores if latest_welford is not None else {},
            "packed_frame": asdict(packed_frame) if packed_frame is not None else None,
            "reason_codes": sorted(
                set(guard_report.reason_codes)
                | (set(latest_outage.reason_codes) if latest_outage is not None else set())
            ),
        }

        feature_digest = hashlib.sha256(
            json.dumps(
                {
                    "causal_digest": guard_report.causal_digest,
                    "config_hash": contract.config_hash,
                    "packed_digest": packed_frame.frame_digest if packed_frame else "empty",
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        feature_payload["feature_digest"] = feature_digest

        if record_audit:
            tiers_summary = (
                {ch: det.tier.value for ch, det in latest_outage.channel_details.items()}
                if latest_outage is not None
                else {}
            )
            audit_entry = self.auditor.record_provenance(
                event_id=f"feat-{feature_digest[:12]}",
                stove_id=guard_report.stove_id,
                decision_ts_utc=guard_report.decision_ts_utc,
                config_hash=contract.config_hash,
                feature_digest=feature_digest,
                tiers_summary=tiers_summary,
                ood_rejected=bool(latest_outage.ood_rejected) if latest_outage is not None else False,
            )
            feature_payload["audit_seq"] = audit_entry.seq
            feature_payload["audit_entry_hash"] = audit_entry.entry_hash

        return feature_payload

    def build_swap_candidate_batch(
        self,
        stove_candidates: Sequence[Mapping[str, Any]],
        decision_ts: str | int | float,
        furnace_id: str = "BF2",
        horizon_seconds: int = 1800,
        batch_id: str | None = None,
        policy: EligibilityPolicy | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Build one multi-stove candidate batch for a single decision point.

        Every stove is computed against the same pinned contract version. If the
        contract is upgraded or rolled back while the batch is in flight, already
        computed stoves are re-screened against the new rules (stoves that lose
        qualification are excluded, never recommended on stale conclusions) and
        uncomputed stoves are marked PENDING_RECOMPUTE rather than blocking delivery.
        """
        requests = [StoveCandidateRequest.from_mapping(item) for item in stove_candidates]
        # Share the decision point / furnace context with the bound featurizer callback.
        prev_decision, prev_furnace = self._batch_decision_ts, self._batch_furnace_id
        self._batch_decision_ts = decision_ts
        self._batch_furnace_id = furnace_id
        try:
            report = self.candidate_coordinator.build_candidate_batch(
                candidates=requests,
                decision_ts=decision_ts,
                furnace_id=furnace_id,
                horizon_seconds=horizon_seconds,
                batch_id=batch_id,
                policy=policy,
            )
            if not persist:
                return report.to_dict()

            receipt = self.candidate_coordinator.deliver_batch(report)
        finally:
            self._batch_decision_ts, self._batch_furnace_id = prev_decision, prev_furnace

        # Record hash-chained provenance only for stoves actually booked this attempt;
        # idempotent replays must not append duplicate provenance rows.
        for cand in report.candidates:
            if cand.stove_id in receipt.new_stove_ids:
                frame = cand.feature_frame or {}
                outage = frame.get("outage_resolution") or {}
                self.auditor.record_provenance(
                    event_id=f"batch-{report.batch_id[:12]}-{cand.stove_id}",
                    stove_id=cand.stove_id,
                    decision_ts_utc=report.decision_ts_utc,
                    config_hash=cand.config_hash,
                    feature_digest=cand.feature_digest,
                    tiers_summary=outage.get("tiers") or {},
                    ood_rejected=cand.ood_rejected,
                )

        payload = report.to_dict()
        payload["persisted"] = receipt.persisted
        payload["idempotent_replay"] = receipt.idempotent_replay
        payload["write_attempt"] = receipt.write_attempt
        payload["newly_booked_stove_ids"] = list(receipt.new_stove_ids)
        payload["already_booked_stove_ids"] = list(receipt.duplicate_stove_ids)
        payload["delivery"] = {
            "booked_stove_ids": list(receipt.booked_stove_ids),
            "recorded_at_utc": receipt.recorded_at_utc,
            "degraded_db": receipt.degraded_db,
        }
        return payload

    def fetch_swap_candidate_batch(self, batch_id: str) -> dict[str, Any] | None:
        """Return a previously delivered candidate batch (header plus booked stoves)."""
        return self.candidate_coordinator.fetch_delivered_batch(batch_id)

    def run_demo(self) -> dict[str, Any]:
        """Run nominal multi-schema swap feature generation, batch invariance, and probe."""
        root = _project_root()
        stream_data = self._load_json_safe(root / "sample_data" / "stove_stream_mixed.json", default={})
        eval_data = self._load_json_safe(root / "sample_data" / "swap_eval_slices.json", default={})

        featurized = self.featurize_stream(
            raw_ticks=stream_data.get("ticks") or [],
            decision_ts=stream_data.get("decision_ts") or "2026-12-06T08:30:00Z",
            furnace_id=stream_data.get("furnace_id") or "BF2",
            stove_id=stream_data.get("stove_id") or "BF2-S2",
            horizon_seconds=int(stream_data.get("horizon_seconds", 1800)),
        )
        batch_check = self.batch_packer.verify_batch_invariance(eval_data.get("batch_sequences") or [])
        probe_report = self.leak_probe.run_probe(
            raw_samples=eval_data.get("samples") or [],
            reference_features=eval_data.get("reference_features"),
            explicit_empty_slices=eval_data.get("explicit_empty_slices") or [],
        )
        chain_check = self.auditor.verify_chain()
        return {
            "mode": "demo",
            "featurized_frame": featurized,
            "batch_invariance": batch_check,
            "probe_summary": {
                "overall_status": probe_report.overall_status,
                "leakage_detected": probe_report.leakage_detected,
                "max_psi": probe_report.max_psi,
                "slices": [asdict(s) for s in probe_report.slice_reports],
            },
            "audit_chain": asdict(chain_check),
        }

    def run_degraded(self) -> dict[str, Any]:
        """Run dirty outage, OOD free-energy rejection, and empty-slice degraded diagnostics."""
        root = _project_root()
        outage_data = self._load_json_safe(root / "sample_data" / "thermo_outage_cases.json", default={})
        contract = self.contract_vault.get_active_contract()

        outage_results = []
        for case in outage_data.get("cases") or []:
            decision = self.outage_resolver.resolve_and_score(
                reading=case,
                config_hash=contract.config_hash,
                proxy_coupling=contract.proxy_coupling,
                calibration_temperature=contract.calibration_temperature,
                ood_energy_threshold=contract.ood_energy_threshold,
                ood_z_norm_limit=contract.ood_z_norm_limit,
            )
            outage_results.append(
                {
                    "case_name": case.get("case_name"),
                    "stove_id": decision.stove_id,
                    "tiers": {ch: det.tier.value for ch, det in decision.channel_details.items()},
                    "effective_confidence": decision.effective_confidence,
                    "calibrated_swap_prob": decision.calibrated_swap_prob,
                    "free_energy": decision.free_energy,
                    "ood_rejected": decision.ood_rejected,
                    "reason_codes": list(decision.reason_codes),
                }
            )

        empty_probe = self.leak_probe.run_probe(
            raw_samples=[],
            reference_features=None,
            explicit_empty_slices=["unassigned_reserve_slice"],
        )
        return {
            "mode": "degraded",
            "contract_version": contract.version,
            "config_hash": contract.config_hash,
            "outage_cases": outage_results,
            "empty_slice_probe": {
                "overall_status": empty_probe.overall_status,
                "slices": [asdict(s) for s in empty_probe.slice_reports],
            },
        }
