"""Unit tests for thermo_outage_fallback 3-tier hierarchy, calibration, and OOD check."""

from __future__ import annotations

import math
import unittest

from blast_stove_feats.thermo_outage_fallback import FallbackTier, ThermoOutageResolver


class TestThermoOutageFallback(unittest.TestCase):
    def setUp(self) -> None:
        self.baselines = {
            "BF2:BF2-S3:ON_GAS": {
                "dome_temp_c": 1298.0,
                "checker_upper_c": 1185.0,
                "checker_lower_c": 284.0,
                "blast_pressure_kpa": 396.0,
                "blast_flow_km3h": 298.0,
            }
        }
        self.resolver = ThermoOutageResolver(stove_baselines=self.baselines)

    def test_three_tier_fallback_and_ood_free_energy_rejection(self) -> None:
        # Tier 1 + Tier 2 proxy
        proxy_case = {
            "furnace_id": "BF2",
            "stove_id": "BF2-S2",
            "phase": "BOTTLED",
            "dome_temp_c": -999.0,
            "checker_upper_c": None,
            "checker_lower_c": 330.0,
            "blast_pressure_kpa": 409.0,
            "adjacent_dome_c": 1352.0,
            "tuyere_bus_temp_c": 1295.0,
        }
        res_proxy = self.resolver.resolve_and_score(proxy_case, config_hash="cfg-a")
        self.assertEqual(res_proxy.channel_details["dome_temp_c"].tier, FallbackTier.ADJACENT_PROXY)
        self.assertEqual(res_proxy.channel_details["checker_upper_c"].tier, FallbackTier.ADJACENT_PROXY)
        self.assertEqual(res_proxy.channel_details["checker_lower_c"].tier, FallbackTier.LIVE_SENSOR)
        self.assertIn("THERMO_OUTAGE_PROXY_USED", res_proxy.reason_codes)

        # Tier 3 stove historical baseline
        base_case = {
            "furnace_id": "BF2",
            "stove_id": "BF2-S3",
            "phase": "ON_GAS",
            "dome_temp_c": "OPEN_CIRCUIT",
            "checker_upper_c": "FAULT",
            "checker_lower_c": None,
            "blast_pressure_kpa": -5.0,
        }
        res_base = self.resolver.resolve_and_score(base_case, config_hash="cfg-a")
        self.assertEqual(res_base.channel_details["dome_temp_c"].tier, FallbackTier.STOVE_BASELINE)
        self.assertAlmostEqual(res_base.resolved_values["dome_temp_c"], 1298.0, places=4)
        self.assertIn("THERMO_OUTAGE_BASELINE_USED", res_base.reason_codes)

        # OOD thermal runaway sample triggers Helmholtz free energy rejection
        ood_case = {
            "furnace_id": "BF2",
            "stove_id": "BF2-S1",
            "phase": "BOTTLED",
            "dome_temp_c": 1950.0,
            "checker_upper_c": 1810.0,
            "checker_lower_c": 880.0,
            "blast_pressure_kpa": 920.0,
        }
        res_ood = self.resolver.resolve_and_score(ood_case, config_hash="cfg-a")
        self.assertTrue(res_ood.ood_rejected)
        self.assertLessEqual(res_ood.calibrated_swap_prob, 0.15)
        self.assertIn("OOD_FREE_ENERGY_REJECTED", res_ood.reason_codes)

    def test_healthy_live_sensor_tier_one(self) -> None:
        healthy = {
            "furnace_id": "BF2",
            "stove_id": "BF2-S1",
            "phase": "BOTTLED",
            "dome_temp_c": 1348.0,
            "checker_upper_c": 1244.0,
            "checker_lower_c": 330.0,
            "blast_pressure_kpa": 409.0,
        }
        res = self.resolver.resolve_and_score(healthy, config_hash="cfg-1")
        self.assertEqual(res.effective_confidence, 1.0)
        self.assertFalse(res.ood_rejected)
        self.assertEqual(res.reason_codes, ())

    def test_temperature_scaling_tempers_confidence(self) -> None:
        healthy = {
            "furnace_id": "BF2",
            "stove_id": "BF2-S1",
            "phase": "BOTTLED",
            "dome_temp_c": 1358.0,
            "checker_upper_c": 1255.0,
            "checker_lower_c": 336.0,
            "blast_pressure_kpa": 410.0,
        }
        res = self.resolver.resolve_and_score(healthy, config_hash="cfg-cal", calibration_temperature=2.0)
        self.assertLess(abs(res.calibrated_swap_prob - 0.5), abs(res.uncalibrated_swap_prob - 0.5))

    def test_config_hash_cache_hits_and_invalidates(self) -> None:
        reading = {"furnace_id": "BF2", "stove_id": "BF2-S1", "phase": "BOTTLED", "dome_temp_c": 1345.0}
        r1 = self.resolver.resolve_and_score(reading, config_hash="cfg-x")
        r2 = self.resolver.resolve_and_score(reading, config_hash="cfg-x")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        self.resolver.invalidate_cache("cfg-y")
        r3 = self.resolver.resolve_and_score(reading, config_hash="cfg-y")
        self.assertFalse(r3.cache_hit)

    def test_pressure_proxy_from_blast_flow(self) -> None:
        reading = {
            "furnace_id": "BF2",
            "stove_id": "BF2-S2",
            "phase": "ON_BLAST",
            "dome_temp_c": 1265.0,
            "checker_upper_c": 1150.0,
            "checker_lower_c": 248.0,
            "blast_pressure_kpa": None,
            "blast_flow_km3h": 315.0,
        }
        res = self.resolver.resolve_and_score(reading, config_hash="cfg-flow")
        self.assertEqual(res.channel_details["blast_pressure_kpa"].tier, FallbackTier.ADJACENT_PROXY)
        self.assertTrue(math.isfinite(res.resolved_values["blast_pressure_kpa"]))

    def test_nan_and_string_fault_treated_as_outage(self) -> None:
        reading = {
            "furnace_id": "BF2",
            "stove_id": "BF2-S3",
            "phase": "ON_GAS",
            "dome_temp_c": float("nan"),
            "checker_upper_c": float("inf"),
            "checker_lower_c": "SENSOR_ERR",
            "blast_pressure_kpa": 397.0,
        }
        res = self.resolver.resolve_and_score(reading, config_hash="cfg-nan")
        self.assertEqual(res.channel_details["dome_temp_c"].tier, FallbackTier.STOVE_BASELINE)
        self.assertEqual(res.channel_details["checker_upper_c"].tier, FallbackTier.STOVE_BASELINE)
        self.assertEqual(res.channel_details["checker_lower_c"].tier, FallbackTier.STOVE_BASELINE)
        self.assertEqual(res.channel_details["blast_pressure_kpa"].tier, FallbackTier.LIVE_SENSOR)


if __name__ == "__main__":
    unittest.main()
