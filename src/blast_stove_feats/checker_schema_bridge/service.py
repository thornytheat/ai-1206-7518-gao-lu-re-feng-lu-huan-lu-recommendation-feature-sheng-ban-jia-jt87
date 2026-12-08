"""Multi-version checker schema migration, DAG cycle check, and config-hash cache."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from .contracts import (
    BASE_CHECKER_FIELDS,
    DEFAULT_BINNING_EDGES,
    DEFAULT_DERIVED_DAG,
    SUPPORTED_SCHEMA_VERSIONS,
    CyclicFeatureGraphError,
    DerivedFeatureNode,
    MigratedCheckerFrame,
    UnsupportedSchemaVersionError,
)


def _to_float_or_none(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    if isinstance(val, str):
        text = val.strip()
        if not text or text.upper() in {"NA", "N/A", "NULL", "NONE", "FAULT", "OPEN_CIRCUIT", "-"}:
            return None
        try:
            fval = float(text)
        except ValueError:
            return None
        return fval if math.isfinite(fval) else None
    return None


def _compute_bin_index(value: float | None, edges: Sequence[float]) -> int:
    if value is None or not math.isfinite(value):
        return -1
    idx = 0
    for edge in edges:
        if value >= edge:
            idx += 1
        else:
            break
    return idx


def _eval_node(node: DerivedFeatureNode, env: Mapping[str, float | None]) -> float:
    vals = [env.get(dep) for dep in node.dependencies]
    if any(v is None for v in vals):
        return 0.0
    nums = [float(v) for v in vals if v is not None]
    if node.op == "diff":
        base = (nums[0] - nums[1]) if len(nums) >= 2 else (nums[0] if nums else 0.0)
        return round(base * node.scale, 6)
    if node.op == "sum":
        return round(sum(nums) * node.scale, 6)
    if node.op == "weighted_sum":
        weights = list(node.weights) if len(node.weights) == len(nums) else [1.0] * len(nums)
        total = sum(v * w for v, w in zip(nums, weights))
        return round(total * node.scale, 6)
    if node.op == "ratio_offset":
        if len(nums) >= 2:
            denom = nums[1] if abs(nums[1]) > 1e-6 else 1.0
            return round((nums[0] / denom) * 1000.0 * node.scale, 6)
        return round(nums[0] * node.scale, 6) if nums else 0.0
    if node.op == "mean":
        return round((sum(nums) / len(nums)) * node.scale, 6) if nums else 0.0
    return round(sum(nums) * node.scale, 6)


class CheckerSchemaBridge:
    """Migrates v1/v2/v3 checker schemas to v3, evaluates DAG features, and caches by config_hash."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], MigratedCheckerFrame] = {}
        self._active_config_hash: str | None = None
        self._hits: int = 0
        self._misses: int = 0
        self._invalidations: int = 0

    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        """Clear cached migrated frames whenever stove contract config_hash rotates."""
        cleared = len(self._cache)
        self._cache.clear()
        if new_config_hash is not None:
            self._active_config_hash = new_config_hash
        self._invalidations += 1
        return cleared

    def cache_stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
            "invalidations": self._invalidations,
            "active_config_hash": self._active_config_hash,
        }

    def detect_and_order_dag(
        self,
        raw_nodes: Sequence[DerivedFeatureNode | Mapping[str, Any]],
    ) -> list[DerivedFeatureNode]:
        """Validate derived feature graph is acyclic via 3-color DFS and return topological order."""
        nodes: list[DerivedFeatureNode] = [
            n if isinstance(n, DerivedFeatureNode) else DerivedFeatureNode.from_mapping(n)
            for n in raw_nodes
        ]
        by_name: dict[str, DerivedFeatureNode] = {}
        for node in nodes:
            if node.name in by_name:
                raise ValueError(f"Duplicate derived feature node: {node.name}")
            by_name[node.name] = node

        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited
        stack: list[str] = []
        order: list[DerivedFeatureNode] = []

        def dfs(name: str) -> None:
            st = state.get(name, 0)
            if st == 1:
                idx = stack.index(name)
                raise CyclicFeatureGraphError(stack[idx:] + [name])
            if st == 2:
                return
            state[name] = 1
            stack.append(name)
            node = by_name[name]
            for dep in node.dependencies:
                if dep in by_name:
                    dfs(dep)
            stack.pop()
            state[name] = 2
            order.append(node)

        for node in nodes:
            if state.get(node.name, 0) == 0:
                dfs(node.name)
        return order

    def _convert_to_v3_values(
        self,
        payload: Mapping[str, Any],
        source_version: str,
    ) -> tuple[dict[str, float | None], list[str]]:
        ver = source_version.strip().lower()
        if ver not in SUPPORTED_SCHEMA_VERSIONS:
            raise UnsupportedSchemaVersionError(f"Unsupported schema_version: {source_version!r}")

        notes: list[str] = []
        if ver == "v1":
            vault_f = _to_float_or_none(payload.get("vault_temp_f"))
            dome_c = ((vault_f - 32.0) * (5.0 / 9.0)) if vault_f is not None else _to_float_or_none(payload.get("dome_temp_c"))
            mid_c = _to_float_or_none(payload.get("checker_mid_c"))
            if mid_c is not None and dome_c is not None:
                upper_c = mid_c + 0.35 * (dome_c - mid_c)
            else:
                upper_c = _to_float_or_none(payload.get("checker_upper_c"))
            lower_c = _to_float_or_none(payload.get("flue_temp_c"))
            if lower_c is None:
                lower_c = _to_float_or_none(payload.get("checker_lower_c"))
            bar = _to_float_or_none(payload.get("wind_press_bar"))
            press_kpa = (bar * 100.0) if bar is not None else _to_float_or_none(payload.get("blast_pressure_kpa"))
            notes.append("migrated_v1_fahrenheit_bar_to_v3")
        elif ver == "v2":
            dome_c = _to_float_or_none(payload.get("dome_temp_c"))
            mid_c = _to_float_or_none(payload.get("checker_mid_c"))
            upper_c = _to_float_or_none(payload.get("checker_upper_c"))
            if upper_c is None and mid_c is not None and dome_c is not None:
                upper_c = mid_c + 0.30 * (dome_c - mid_c)
            lower_c = _to_float_or_none(payload.get("checker_lower_c"))
            press_kpa = _to_float_or_none(payload.get("blast_pressure_kpa"))
            notes.append("migrated_v2_checker_mid_to_v3")
        else:
            dome_c = _to_float_or_none(payload.get("dome_temp_c"))
            upper_c = _to_float_or_none(payload.get("checker_upper_c"))
            lower_c = _to_float_or_none(payload.get("checker_lower_c"))
            press_kpa = _to_float_or_none(payload.get("blast_pressure_kpa"))
            notes.append("native_v3_validated")

        flow = _to_float_or_none(payload.get("blast_flow_km3h"))
        cal = _to_float_or_none(payload.get("gas_calorific_kj"))

        canonical: dict[str, float | None] = {
            "dome_temp_c": round(dome_c, 6) if dome_c is not None else None,
            "checker_upper_c": round(upper_c, 6) if upper_c is not None else None,
            "checker_lower_c": round(lower_c, 6) if lower_c is not None else None,
            "blast_pressure_kpa": round(press_kpa, 6) if press_kpa is not None else None,
            "blast_flow_km3h": round(flow, 6) if flow is not None else None,
            "gas_calorific_kj": round(cal, 6) if cal is not None else None,
        }
        return canonical, notes

    def migrate_record(
        self,
        raw_record: Mapping[str, Any],
        config_hash: str,
        binning_edges: Mapping[str, Sequence[float]] | None = None,
        derived_dag: Sequence[DerivedFeatureNode | Mapping[str, Any]] | None = None,
    ) -> MigratedCheckerFrame:
        """Migrate one record to v3, check DAG acyclicity, compute bins, and cache by config_hash."""
        if self._active_config_hash is not None and self._active_config_hash != config_hash:
            self.invalidate_cache(config_hash)
        elif self._active_config_hash is None:
            self._active_config_hash = config_hash

        # Validate DAG before returning cached entries if a custom DAG is provided
        dag_spec = derived_dag if derived_dag is not None else DEFAULT_DERIVED_DAG
        ordered_dag = self.detect_and_order_dag(dag_spec)

        record_fp = hashlib.sha256(
            json.dumps(dict(raw_record), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        ).hexdigest()
        cache_key = (record_fp, config_hash)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._hits += 1
            return MigratedCheckerFrame(
                tick_id=cached.tick_id,
                stove_id=cached.stove_id,
                furnace_id=cached.furnace_id,
                phase=cached.phase,
                source_schema_version=cached.source_schema_version,
                target_schema_version=cached.target_schema_version,
                canonical_values=dict(cached.canonical_values),
                derived_features=dict(cached.derived_features),
                binned_features=dict(cached.binned_features),
                migration_notes=cached.migration_notes,
                config_hash=cached.config_hash,
                cache_hit=True,
                passthrough_sensors=dict(cached.passthrough_sensors),
            )

        self._misses += 1
        source_ver = str(raw_record.get("schema_version") or "v3").lower()
        payload = raw_record.get("payload") if isinstance(raw_record.get("payload"), Mapping) else raw_record
        canonical, notes = self._convert_to_v3_values(payload, source_ver)

        env: dict[str, float | None] = dict(canonical)
        derived: dict[str, float] = {}
        for node in ordered_dag:
            val = _eval_node(node, env)
            derived[node.name] = val
            env[node.name] = val

        edges_map = binning_edges or DEFAULT_BINNING_EDGES
        binned: dict[str, int] = {}
        for field_name in BASE_CHECKER_FIELDS:
            if field_name in edges_map:
                binned[f"{field_name}_bin"] = _compute_bin_index(canonical.get(field_name), edges_map[field_name])

        passthrough: dict[str, Any] = {}
        for extra_key in ("adjacent_dome_c", "tuyere_bus_temp_c"):
            if extra_key in payload:
                passthrough[extra_key] = _to_float_or_none(payload.get(extra_key))

        frame = MigratedCheckerFrame(
            tick_id=str(raw_record.get("tick_id") or "tick-0"),
            stove_id=str(raw_record.get("stove_id") or "BF2-S1"),
            furnace_id=str(raw_record.get("furnace_id") or "BF2"),
            phase=str(raw_record.get("phase") or "BOTTLED").upper(),
            source_schema_version=source_ver,
            target_schema_version="v3",
            canonical_values=canonical,
            derived_features=derived,
            binned_features=binned,
            migration_notes=tuple(notes),
            config_hash=config_hash,
            cache_hit=False,
            passthrough_sensors=passthrough,
        )
        self._cache[cache_key] = frame
        return frame


_DEFAULT_BRIDGE = CheckerSchemaBridge()


def get_default_bridge() -> CheckerSchemaBridge:
    """Return process-wide schema bridge instance for cache invalidation hooks."""
    return _DEFAULT_BRIDGE


def invalidate_bridge_cache(new_config_hash: str | None = None) -> int:
    """Public cache invalidation hook invoked on contract upgrade or rollback."""
    return _DEFAULT_BRIDGE.invalidate_cache(new_config_hash=new_config_hash)
