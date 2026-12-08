"""Regenerator-checker schema bridge contracts and cycle exceptions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


SUPPORTED_SCHEMA_VERSIONS: tuple[str, ...] = ("v1", "v2", "v3")

BASE_CHECKER_FIELDS: tuple[str, ...] = (
    "dome_temp_c",
    "checker_upper_c",
    "checker_lower_c",
    "blast_pressure_kpa",
    "blast_flow_km3h",
    "gas_calorific_kj",
)

DEFAULT_BINNING_EDGES: dict[str, list[float]] = {
    "dome_temp_c": [1150.0, 1250.0, 1320.0, 1380.0],
    "checker_upper_c": [1000.0, 1120.0, 1220.0, 1300.0],
    "checker_lower_c": [180.0, 250.0, 320.0, 390.0],
    "blast_pressure_kpa": [340.0, 380.0, 415.0, 450.0],
}

DEFAULT_DERIVED_DAG: list[dict[str, Any]] = [
    {
        "name": "thermal_head",
        "dependencies": ["dome_temp_c", "checker_lower_c"],
        "op": "diff",
        "scale": 1.0,
    },
    {
        "name": "checker_gradient",
        "dependencies": ["checker_upper_c", "checker_lower_c"],
        "op": "diff",
        "scale": 1.0,
    },
    {
        "name": "blast_reserve_index",
        "dependencies": ["thermal_head", "checker_gradient", "blast_pressure_kpa"],
        "op": "weighted_sum",
        "weights": [0.45, 0.35, 0.2],
        "scale": 0.001,
    },
    {
        "name": "swap_urgency_score",
        "dependencies": ["blast_reserve_index", "dome_temp_c"],
        "op": "ratio_offset",
        "scale": 1.0,
    },
]


class UnsupportedSchemaVersionError(ValueError):
    """Raised when an input record specifies an unknown checker schema version."""


class CyclicFeatureGraphError(ValueError):
    """Raised when derived regenerator-checker feature definitions contain a dependency cycle."""

    def __init__(self, cycle_path: list[str]) -> None:
        self.cycle_path = list(cycle_path)
        super().__init__(f"DAG_CYCLE_DETECTED: {' -> '.join(self.cycle_path)}")


@dataclass(frozen=True)
class DerivedFeatureNode:
    """Single derived checker feature formula node in a feature DAG."""

    name: str
    dependencies: tuple[str, ...]
    op: str = "diff"
    weights: tuple[float, ...] = ()
    scale: float = 1.0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "DerivedFeatureNode":
        name = str(raw.get("name") or "").strip()
        if not name:
            raise ValueError("Derived feature node must have a non-empty name")
        deps = tuple(str(d).strip() for d in (raw.get("dependencies") or ()) if str(d).strip())
        op = str(raw.get("op") or "diff").strip().lower()
        weights = tuple(float(w) for w in (raw.get("weights") or ()))
        scale = float(raw.get("scale", 1.0))
        return cls(name=name, dependencies=deps, op=op, weights=weights, scale=scale)


@dataclass(frozen=True)
class MigratedCheckerFrame:
    """Normalized v3 checker thermal record with derived features and discrete bins."""

    tick_id: str
    stove_id: str
    furnace_id: str
    phase: str
    source_schema_version: str
    target_schema_version: str
    canonical_values: dict[str, float | None]
    derived_features: dict[str, float]
    binned_features: dict[str, int]
    migration_notes: tuple[str, ...]
    config_hash: str
    cache_hit: bool = False
    passthrough_sensors: dict[str, Any] = field(default_factory=dict)
