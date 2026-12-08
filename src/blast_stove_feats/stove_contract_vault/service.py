"""SQLite WAL optimistic-locked stove contract vault with downstream cache invalidation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

from ..checker_schema_bridge.service import CheckerSchemaBridge, invalidate_bridge_cache
from ..hotblast_feat_audit.service import HotblastFeatAudit, invalidate_audit_cache
from ..stove_wal_db import (
    OptimisticVersionConflictError,
    StoveWalDatabase,
    canonical_config_hash,
)
from ..thermo_outage_fallback.service import ThermoOutageResolver, invalidate_outage_cache
from .contracts import (
    DOWNSTREAM_CACHE_TARGETS,
    ContractTransitionReceipt,
    StaleContractSubmissionError,
    StoveContractSnapshot,
)


class StoveContractVault:
    """Manages stove schema/binning contract lifecycle and broadcasts config_hash invalidation."""

    def __init__(
        self,
        db_path: str | Path,
        seed_config_path: str | Path | None = None,
        seed_payload: Mapping[str, Any] | None = None,
        bridge: CheckerSchemaBridge | None = None,
        resolver: ThermoOutageResolver | None = None,
        auditor: HotblastFeatAudit | None = None,
        extra_invalidators: Mapping[str, Callable[[str], int]] | None = None,
    ) -> None:
        self._db = StoveWalDatabase(db_path)
        self._bridge = bridge
        self._resolver = resolver
        self._auditor = auditor
        self._extra_invalidators = dict(extra_invalidators or {})

        initial_payload = self._resolve_seed_payload(seed_config_path, seed_payload)
        seeded = self._db.ensure_seeded_contract(initial_payload)
        self._broadcast_invalidation(str(seeded["config_hash"]))

    @property
    def db(self) -> StoveWalDatabase:
        return self._db

    @property
    def degraded_db(self) -> bool:
        return self._db.degraded_db

    @property
    def fallback_reason(self) -> str | None:
        return self._db.fallback_reason

    def close(self) -> None:
        self._db.close()

    def _resolve_seed_payload(
        self,
        seed_config_path: str | Path | None,
        seed_payload: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if seed_payload is not None:
            return dict(seed_payload)
        if seed_config_path is not None and Path(seed_config_path).is_file():
            return json.loads(Path(seed_config_path).read_text(encoding="utf-8"))
        return {
            "version": 1,
            "schema_version": "v3",
            "binning_edges": {
                "dome_temp_c": [1150.0, 1250.0, 1320.0, 1380.0],
                "checker_upper_c": [1000.0, 1120.0, 1220.0, 1300.0],
                "checker_lower_c": [180.0, 250.0, 320.0, 390.0],
                "blast_pressure_kpa": [340.0, 380.0, 415.0, 450.0],
            },
            "ood_energy_threshold": -0.45,
            "ood_z_norm_limit": 6.5,
            "calibration_temperature": 1.35,
            "proxy_coupling": {},
            "derived_dag": [],
            "updated_by": "default_seed",
            "note": "Default stove contract",
        }

    def _broadcast_invalidation(self, new_config_hash: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        c_bridge = invalidate_bridge_cache(new_config_hash)
        if self._bridge is not None:
            c_bridge += self._bridge.invalidate_cache(new_config_hash)
        counts["checker_schema_bridge"] = c_bridge

        c_outage = invalidate_outage_cache(new_config_hash)
        if self._resolver is not None:
            c_outage += self._resolver.invalidate_cache(new_config_hash)
        counts["thermo_outage_fallback"] = c_outage

        c_audit = invalidate_audit_cache(new_config_hash)
        if self._auditor is not None:
            c_audit += self._auditor.invalidate_cache(new_config_hash)
        counts["hotblast_feat_audit"] = c_audit

        for name, fn in self._extra_invalidators.items():
            counts[name] = counts.get(name, 0) + int(fn(new_config_hash))
        return counts

    def get_active_contract(self) -> StoveContractSnapshot:
        raw = self._db.get_active_contract()
        if raw is None:
            raise RuntimeError("No active stove contract found in WAL vault")
        return StoveContractSnapshot.from_mapping(raw)

    def list_history(self) -> list[StoveContractSnapshot]:
        return [StoveContractSnapshot.from_mapping(row) for row in self._db.list_contract_history()]

    def preview_config_hash(self, patch: Mapping[str, Any]) -> str:
        active = self._db.get_active_contract() or {}
        merged = dict(active)
        merged.update(patch)
        return canonical_config_hash(merged)

    def upgrade_contract(
        self,
        expected_version: int,
        patch: Mapping[str, Any],
        updated_by: str = "furnace_engineer",
        note: str = "Schema/binning upgrade",
    ) -> ContractTransitionReceipt:
        """Upgrade contract under BEGIN IMMEDIATE optimistic lock and invalidate 3 caches."""
        if "derived_dag" in patch and self._bridge is not None:
            self._bridge.detect_and_order_dag(patch["derived_dag"])

        try:
            prev_ver, new_raw = self._db.apply_optimistic_upgrade(
                expected_version=expected_version,
                patch=patch,
                updated_by=updated_by,
                note=note,
            )
        except OptimisticVersionConflictError as exc:
            raise StaleContractSubmissionError(exc.expected_version, exc.actual_version) from exc

        snap = StoveContractSnapshot.from_mapping(new_raw)
        cleared_counts = self._broadcast_invalidation(snap.config_hash)
        return ContractTransitionReceipt(
            action="upgrade",
            accepted=True,
            previous_version=prev_ver,
            new_version=snap.version,
            config_hash=snap.config_hash,
            invalidated_modules=DOWNSTREAM_CACHE_TARGETS,
            cleared_cache_counts=cleared_counts,
            degraded_db=self._db.degraded_db,
            fallback_reason=self._db.fallback_reason,
            snapshot=snap,
            reason_code="CONTRACT_UPGRADED",
        )

    def rollback_contract(
        self,
        expected_version: int,
        target_version: int,
        updated_by: str = "furnace_engineer",
        note: str = "Contract rollback",
    ) -> ContractTransitionReceipt:
        """Roll back to target_version under optimistic lock and invalidate 3 caches."""
        try:
            prev_ver, new_raw = self._db.apply_optimistic_rollback(
                expected_version=expected_version,
                target_version=target_version,
                updated_by=updated_by,
                note=note,
            )
        except OptimisticVersionConflictError as exc:
            raise StaleContractSubmissionError(exc.expected_version, exc.actual_version) from exc

        snap = StoveContractSnapshot.from_mapping(new_raw)
        cleared_counts = self._broadcast_invalidation(snap.config_hash)
        return ContractTransitionReceipt(
            action="rollback",
            accepted=True,
            previous_version=prev_ver,
            new_version=snap.version,
            config_hash=snap.config_hash,
            invalidated_modules=DOWNSTREAM_CACHE_TARGETS,
            cleared_cache_counts=cleared_counts,
            degraded_db=self._db.degraded_db,
            fallback_reason=self._db.fallback_reason,
            snapshot=snap,
            reason_code="CONTRACT_ROLLED_BACK",
            metadata={"restored_from_version": target_version},
        )
