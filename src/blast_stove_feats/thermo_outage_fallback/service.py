"""Three-tier thermocouple outage fallback, temperature calibration, and free-energy OOD guard."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping

from .contracts import (
    CRITICAL_CHANNELS,
    DEFAULT_PHASE_BASELINES,
    DEFAULT_PROXY_COUPLING,
    PHYSICAL_BOUNDS,
    TIER_CONFIDENCE_WEIGHTS,
    ChannelResolution,
    FallbackTier,
    OutageFallbackDecision,
)


def _shifted_logsumexp(logits: list[float]) -> float:
    max_val = max(logits)
    shifted_sum = sum(math.exp(x - max_val) for x in logits)
    return max_val + math.log(shifted_sum)


def _shifted_softmax(logits: list[float]) -> list[float]:
    max_val = max(logits)
    exps = [math.exp(x - max_val) for x in logits]
    denom = sum(exps)
    return [val / denom for val in exps]


def _is_healthy_sensor(channel: str, raw_val: Any) -> tuple[bool, float | None]:
    if isinstance(raw_val, bool) or raw_val is None:
        return False, None
    try:
        fval = float(raw_val)
    except (TypeError, ValueError):
        return False, None
    if not math.isfinite(fval):
        return False, None
    low, high = PHYSICAL_BOUNDS.get(channel, (-1e6, 1e6))
    if fval < low or fval > high:
        return False, None
    return True, fval


class ThermoOutageResolver:
    """Resolves thermocouple outages across 3 tiers, calibrates swap prob, and rejects OOD thermal spikes."""

    def __init__(
        self,
        stove_baselines: Mapping[str, Mapping[str, float]] | None = None,
        phase_defaults: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        self._stove_baselines: dict[str, dict[str, float]] = {
            k: {fk: float(fv) for fk, fv in v.items()} for k, v in (stove_baselines or {}).items()
        }
        self._phase_defaults: dict[str, dict[str, float]] = {
            k: {fk: float(fv) for fk, fv in v.items()}
            for k, v in (phase_defaults or DEFAULT_PHASE_BASELINES).items()
        }
        self._policy_cache: dict[str, dict[str, Any]] = {}
        self._active_config_hash: str | None = None
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._invalidations: int = 0

    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        cleared = len(self._policy_cache)
        self._policy_cache.clear()
        if new_config_hash is not None:
            self._active_config_hash = new_config_hash
        self._invalidations += 1
        return cleared

    def cache_stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._policy_cache),
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "invalidations": self._invalidations,
            "active_config_hash": self._active_config_hash,
        }

    def _lookup_baseline(self, furnace_id: str, stove_id: str, phase: str, channel: str) -> tuple[float, str]:
        key = f"{furnace_id}:{stove_id}:{phase.upper()}"
        if key in self._stove_baselines and channel in self._stove_baselines[key]:
            return float(self._stove_baselines[key][channel]), f"stove_baseline:{key}"
        phase_map = self._phase_defaults.get(phase.upper()) or self._phase_defaults["BOTTLED"]
        return float(phase_map.get(channel, 300.0)), f"phase_baseline:{phase.upper()}"

    def _load_or_cache_policy(
        self,
        config_hash: str,
        proxy_coupling: Mapping[str, float] | None,
        calibration_temperature: float,
        ood_energy_threshold: float,
        ood_z_norm_limit: float,
    ) -> tuple[dict[str, Any], bool]:
        if self._active_config_hash is not None and self._active_config_hash != config_hash:
            self.invalidate_cache(config_hash)
        elif self._active_config_hash is None:
            self._active_config_hash = config_hash

        cached = self._policy_cache.get(config_hash)
        if cached is not None:
            self._cache_hits += 1
            return cached, True

        self._cache_misses += 1
        merged_coupling = dict(DEFAULT_PROXY_COUPLING)
        if proxy_coupling:
            for k, v in proxy_coupling.items():
                merged_coupling[k] = float(v)
        policy = {
            "coupling": merged_coupling,
            "calibration_temperature": max(0.05, float(calibration_temperature)),
            "ood_energy_threshold": float(ood_energy_threshold),
            "ood_z_norm_limit": max(0.5, float(ood_z_norm_limit)),
            "policy_digest": hashlib.sha256(
                json.dumps(merged_coupling, sort_keys=True).encode("utf-8")
            ).hexdigest()[:16],
        }
        self._policy_cache[config_hash] = policy
        return policy, False

    def _resolve_proxy_value(
        self,
        channel: str,
        reading: Mapping[str, Any],
        resolved_so_far: Mapping[str, float],
        coupling: Mapping[str, float],
    ) -> tuple[bool, float | None, str]:
        if channel == "dome_temp_c":
            ok, adj = _is_healthy_sensor("dome_temp_c", reading.get("adjacent_dome_c"))
            if ok and adj is not None:
                val = coupling["dome_from_adjacent_alpha"] * adj + coupling["dome_from_adjacent_beta"]
                return True, val, "proxy:adjacent_dome_c"
        elif channel == "checker_upper_c":
            ok, tuyere = _is_healthy_sensor("checker_upper_c", reading.get("tuyere_bus_temp_c"))
            if ok and tuyere is not None:
                val = coupling["checker_upper_from_tuyere_alpha"] * tuyere + coupling["checker_upper_from_tuyere_beta"]
                return True, val, "proxy:tuyere_bus_temp_c"
        elif channel == "checker_lower_c":
            dome_val = resolved_so_far.get("dome_temp_c")
            if dome_val is not None and _is_healthy_sensor("dome_temp_c", reading.get("dome_temp_c"))[0]:
                val = coupling["checker_lower_from_dome_alpha"] * dome_val + coupling["checker_lower_from_dome_beta"]
                return True, val, "proxy:coupled_dome_temp_c"
        elif channel == "blast_pressure_kpa":
            ok, flow = _is_healthy_sensor("blast_flow_km3h", reading.get("blast_flow_km3h"))
            if ok and flow is not None:
                val = coupling["pressure_from_flow_alpha"] * flow + coupling["pressure_from_flow_beta"]
                return True, val, "proxy:blast_flow_km3h"
        return False, None, ""

    def resolve_and_score(
        self,
        reading: Mapping[str, Any],
        config_hash: str,
        proxy_coupling: Mapping[str, float] | None = None,
        calibration_temperature: float = 1.35,
        ood_energy_threshold: float = -0.45,
        ood_z_norm_limit: float = 6.5,
    ) -> OutageFallbackDecision:
        """Resolve all channels via 3-tier hierarchy, compute calibrated swap prob, and run OOD check."""
        policy, cache_hit = self._load_or_cache_policy(
            config_hash=config_hash,
            proxy_coupling=proxy_coupling,
            calibration_temperature=calibration_temperature,
            ood_energy_threshold=ood_energy_threshold,
            ood_z_norm_limit=ood_z_norm_limit,
        )
        furnace_id = str(reading.get("furnace_id") or "BF2")
        stove_id = str(reading.get("stove_id") or "BF2-S1")
        phase = str(reading.get("phase") or "BOTTLED").upper()
        coupling = policy["coupling"]

        resolved_values: dict[str, float] = {}
        channel_details: dict[str, ChannelResolution] = {}
        reason_codes: list[str] = []

        # Track whether raw input has extreme out-of-range telemetry before clamping/fallback
        raw_extreme_spike = False
        for ch in CRITICAL_CHANNELS:
            raw_v = reading.get(ch)
            if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) and math.isfinite(float(raw_v)):
                low, high = PHYSICAL_BOUNDS[ch]
                # Negative sentinel like -999 is thermocouple open-circuit outage; high > upper bound is thermal runaway OOD
                if float(raw_v) > high:
                    raw_extreme_spike = True

            ok_live, live_val = _is_healthy_sensor(ch, raw_v)
            if ok_live and live_val is not None:
                resolved_values[ch] = round(live_val, 6)
                channel_details[ch] = ChannelResolution(
                    channel=ch,
                    value=round(live_val, 6),
                    tier=FallbackTier.LIVE_SENSOR,
                    confidence_weight=TIER_CONFIDENCE_WEIGHTS[FallbackTier.LIVE_SENSOR],
                    source_detail="live_thermocouple",
                    outage_detected=False,
                )
                continue

            ok_proxy, proxy_val, proxy_src = self._resolve_proxy_value(ch, reading, resolved_values, coupling)
            if ok_proxy and proxy_val is not None:
                resolved_values[ch] = round(proxy_val, 6)
                channel_details[ch] = ChannelResolution(
                    channel=ch,
                    value=round(proxy_val, 6),
                    tier=FallbackTier.ADJACENT_PROXY,
                    confidence_weight=TIER_CONFIDENCE_WEIGHTS[FallbackTier.ADJACENT_PROXY],
                    source_detail=proxy_src,
                    outage_detected=True,
                )
                if "THERMO_OUTAGE_PROXY_USED" not in reason_codes:
                    reason_codes.append("THERMO_OUTAGE_PROXY_USED")
                continue

            base_val, base_src = self._lookup_baseline(furnace_id, stove_id, phase, ch)
            resolved_values[ch] = round(base_val, 6)
            channel_details[ch] = ChannelResolution(
                channel=ch,
                value=round(base_val, 6),
                tier=FallbackTier.STOVE_BASELINE,
                confidence_weight=TIER_CONFIDENCE_WEIGHTS[FallbackTier.STOVE_BASELINE],
                source_detail=base_src,
                outage_detected=True,
            )
            if "THERMO_OUTAGE_BASELINE_USED" not in reason_codes:
                reason_codes.append("THERMO_OUTAGE_BASELINE_USED")

        # Flow rate auxiliary channel
        ok_flow, flow_val = _is_healthy_sensor("blast_flow_km3h", reading.get("blast_flow_km3h"))
        if ok_flow and flow_val is not None:
            resolved_values["blast_flow_km3h"] = round(flow_val, 6)
        else:
            b_flow, _ = self._lookup_baseline(furnace_id, stove_id, phase, "blast_flow_km3h")
            resolved_values["blast_flow_km3h"] = round(b_flow, 6)

        eff_conf = sum(d.confidence_weight for d in channel_details.values()) / float(len(CRITICAL_CHANNELS))

        # Compute thermal readiness logits centered around nominal BOTTLED reference
        ref_dome, _ = self._lookup_baseline(furnace_id, stove_id, "BOTTLED", "dome_temp_c")
        ref_press, _ = self._lookup_baseline(furnace_id, stove_id, "BOTTLED", "blast_pressure_kpa")
        z_dome = (resolved_values["dome_temp_c"] - ref_dome) / 35.0
        z_upper = (resolved_values["checker_upper_c"] - 1225.0) / 40.0
        z_lower = (resolved_values["checker_lower_c"] - 315.0) / 35.0
        z_press = (resolved_values["blast_pressure_kpa"] - ref_press) / 14.0
        z_norm = math.sqrt(z_dome**2 + z_upper**2 + z_lower**2 + z_press**2)

        # If extreme runaway spike occurred on raw telemetry, preserve OOD severity in energy signal
        if raw_extreme_spike:
            raw_dome = float(reading.get("dome_temp_c") or 1900.0) if isinstance(reading.get("dome_temp_c"), (int, float)) else 1900.0
            z_norm = max(z_norm, abs(raw_dome - ref_dome) / 35.0)

        readiness_score = (0.95 * z_dome + 0.70 * z_upper - 0.35 * abs(z_press) + 0.85) * eff_conf
        hold_score = -0.45 * z_dome + 0.25 * abs(z_lower) - 0.25
        raw_logits = [round(readiness_score, 6), round(hold_score, 6)]

        uncal_probs = _shifted_softmax(raw_logits)
        t_cal = policy["calibration_temperature"]
        cal_probs = _shifted_softmax([raw_logits[0] / t_cal, raw_logits[1] / t_cal])

        # Helmholtz free energy F(x) = -T * logsumexp(logits / T)
        # Note: under extreme OOD z_norm or weak/negative energy barrier, trigger explicit rejection
        t_ood = 1.0
        free_energy = -t_ood * _shifted_logsumexp([raw_logits[0] / t_ood, raw_logits[1] / t_ood])
        # Penalize free energy upward when out-of-distribution thermal norm grows beyond safe operating envelope
        adjusted_free_energy = free_energy + max(0.0, (z_norm - 3.5) * 0.65)
        ood_rejected = (
            adjusted_free_energy > policy["ood_energy_threshold"]
            or z_norm > policy["ood_z_norm_limit"]
            or raw_extreme_spike
        )

        calibrated_prob = cal_probs[0]
        if ood_rejected:
            calibrated_prob = min(calibrated_prob, 0.15)
            reason_codes.append("OOD_FREE_ENERGY_REJECTED")

        return OutageFallbackDecision(
            furnace_id=furnace_id,
            stove_id=stove_id,
            phase=phase,
            resolved_values=resolved_values,
            channel_details=channel_details,
            effective_confidence=round(eff_conf, 6),
            raw_logits=(raw_logits[0], raw_logits[1]),
            calibrated_swap_prob=round(calibrated_prob, 6),
            uncalibrated_swap_prob=round(uncal_probs[0], 6),
            free_energy=round(adjusted_free_energy, 6),
            z_norm_distance=round(z_norm, 6),
            ood_rejected=ood_rejected,
            reason_codes=tuple(reason_codes),
            config_hash=config_hash,
            cache_hit=cache_hit,
            diagnostics={
                "z_dome": round(z_dome, 6),
                "z_upper": round(z_upper, 6),
                "z_lower": round(z_lower, 6),
                "z_press": round(z_press, 6),
            },
        )


_DEFAULT_RESOLVER = ThermoOutageResolver()


def get_default_resolver() -> ThermoOutageResolver:
    """Return process-wide thermocouple outage resolver."""
    return _DEFAULT_RESOLVER


def invalidate_outage_cache(new_config_hash: str | None = None) -> int:
    """Public cache invalidation hook invoked on contract upgrade or rollback."""
    return _DEFAULT_RESOLVER.invalidate_cache(new_config_hash=new_config_hash)
