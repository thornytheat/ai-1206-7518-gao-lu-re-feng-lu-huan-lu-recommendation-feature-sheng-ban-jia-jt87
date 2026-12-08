"""Stove contract vault data contracts and optimistic version exceptions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


DOWNSTREAM_CACHE_TARGETS: tuple[str, ...] = (
    "checker_schema_bridge",
    "thermo_outage_fallback",
    "hotblast_feat_audit",
)


class StaleContractSubmissionError(ValueError):
    """Raised when an upgrade or rollback carries a stale expected_version."""

    def __init__(self, expected_version: int, active_version: int) -> None:
        self.expected_version = expected_version
        self.active_version = active_version
        super().__init__(
            f"STALE_CONTRACT_VERSION: expected={expected_version}, active={active_version}"
        )


@dataclass(frozen=True)
class StoveContractSnapshot:
    """Immutable view of an active or historical blast stove feature contract."""

    version: int
    schema_version: str
    binning_edges: dict[str, list[float]]
    ood_energy_threshold: float
    ood_z_norm_limit: float
    calibration_temperature: float
    proxy_coupling: dict[str, float]
    derived_dag: list[dict[str, Any]]
    config_hash: str
    updated_by: str
    updated_at_utc: str
    note: str
    degraded_db: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "StoveContractSnapshot":
        edges = {
            str(k): [float(x) for x in v]
            for k, v in dict(raw.get("binning_edges") or {}).items()
        }
        coupling = {
            str(k): float(v)
            for k, v in dict(raw.get("proxy_coupling") or {}).items()
        }
        dag = [dict(node) for node in (raw.get("derived_dag") or ())]
        return cls(
            version=int(raw.get("version", 1)),
            schema_version=str(raw.get("schema_version") or "v3"),
            binning_edges=edges,
            ood_energy_threshold=float(raw.get("ood_energy_threshold", -0.45)),
            ood_z_norm_limit=float(raw.get("ood_z_norm_limit", 6.5)),
            calibration_temperature=float(raw.get("calibration_temperature", 1.35)),
            proxy_coupling=coupling,
            derived_dag=dag,
            config_hash=str(raw.get("config_hash") or ""),
            updated_by=str(raw.get("updated_by") or "seed_bootstrap"),
            updated_at_utc=str(raw.get("updated_at_utc") or ""),
            note=str(raw.get("note") or ""),
            degraded_db=bool(raw.get("degraded_db", False)),
        )


@dataclass(frozen=True)
class ContractTransitionReceipt:
    """Audit receipt emitted after an optimistic-locked contract upgrade or rollback."""

    action: str
    accepted: bool
    previous_version: int
    new_version: int
    config_hash: str
    invalidated_modules: tuple[str, ...]
    cleared_cache_counts: dict[str, int]
    degraded_db: bool
    fallback_reason: str | None
    snapshot: StoveContractSnapshot
    reason_code: str = "OK"
    metadata: dict[str, Any] = field(default_factory=dict)
