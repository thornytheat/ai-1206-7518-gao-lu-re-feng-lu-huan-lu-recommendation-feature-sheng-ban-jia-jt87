"""Unit tests for checker_schema_bridge v1/v2/v3 migration, DAG cycle detection, and cache."""

from __future__ import annotations

import unittest

from blast_stove_feats.checker_schema_bridge import (
    CheckerSchemaBridge,
    CyclicFeatureGraphError,
    UnsupportedSchemaVersionError,
)


class TestCheckerSchemaBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.bridge = CheckerSchemaBridge()

    def test_v1_fahrenheit_bar_migrates_to_v3(self) -> None:
        rec = {
            "tick_id": "V1-1",
            "stove_id": "BF2-S1",
            "schema_version": "v1",
            "vault_temp_f": 2462.0,  # 1350.0 C
            "checker_mid_c": 1200.0,
            "flue_temp_c": 325.0,
            "wind_press_bar": 4.10,
            "blast_flow_km3h": 310.0,
        }
        frame = self.bridge.migrate_record(rec, config_hash="hash-v1")
        self.assertEqual(frame.target_schema_version, "v3")
        self.assertAlmostEqual(frame.canonical_values["dome_temp_c"] or 0.0, 1350.0, places=4)
        self.assertAlmostEqual(frame.canonical_values["blast_pressure_kpa"] or 0.0, 410.0, places=4)
        self.assertAlmostEqual(frame.canonical_values["checker_upper_c"] or 0.0, 1252.5, places=4)
        self.assertAlmostEqual(frame.canonical_values["checker_lower_c"] or 0.0, 325.0, places=4)

    def test_v2_checker_mid_migrates_to_v3(self) -> None:
        rec = {
            "tick_id": "V2-1",
            "stove_id": "BF2-S2",
            "schema_version": "v2",
            "dome_temp_c": 1340.0,
            "checker_mid_c": 1200.0,
            "checker_lower_c": 320.0,
            "blast_pressure_kpa": 405.0,
        }
        frame = self.bridge.migrate_record(rec, config_hash="hash-v2")
        self.assertAlmostEqual(frame.canonical_values["checker_upper_c"] or 0.0, 1242.0, places=4)
        self.assertIn("thermal_head", frame.derived_features)
        self.assertAlmostEqual(frame.derived_features["thermal_head"], 1020.0, places=4)

    def test_derived_dag_cycle_detected_with_path(self) -> None:
        cyclic_dag = [
            {"name": "feat_a", "dependencies": ["feat_c", "dome_temp_c"], "op": "sum"},
            {"name": "feat_b", "dependencies": ["feat_a"], "op": "sum"},
            {"name": "feat_c", "dependencies": ["feat_b"], "op": "sum"},
        ]
        with self.assertRaises(CyclicFeatureGraphError) as ctx:
            self.bridge.detect_and_order_dag(cyclic_dag)
        path = ctx.exception.cycle_path
        self.assertGreaterEqual(len(path), 4)
        self.assertEqual(path[0], path[-1])
        self.assertIn("feat_a", path)
        self.assertIn("feat_b", path)
        self.assertIn("feat_c", path)

    def test_self_loop_cycle_detected(self) -> None:
        self_loop = [{"name": "loop_feat", "dependencies": ["loop_feat"], "op": "sum"}]
        with self.assertRaises(CyclicFeatureGraphError) as ctx:
            self.bridge.migrate_record(
                {"tick_id": "S1", "schema_version": "v3", "dome_temp_c": 1340.0},
                config_hash="hash-self",
                derived_dag=self_loop,
            )
        self.assertEqual(ctx.exception.cycle_path, ["loop_feat", "loop_feat"])

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        rec = {
            "tick_id": "C1",
            "schema_version": "v3",
            "dome_temp_c": 1350.0,
            "checker_upper_c": 1245.0,
            "checker_lower_c": 330.0,
            "blast_pressure_kpa": 410.0,
        }
        f1 = self.bridge.migrate_record(rec, config_hash="cfg-1")
        f2 = self.bridge.migrate_record(rec, config_hash="cfg-1")
        self.assertFalse(f1.cache_hit)
        self.assertTrue(f2.cache_hit)

        self.bridge.invalidate_cache("cfg-2")
        f3 = self.bridge.migrate_record(rec, config_hash="cfg-2")
        self.assertFalse(f3.cache_hit)
        stats = self.bridge.cache_stats()
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 2)

    def test_unsupported_schema_version_raises(self) -> None:
        with self.assertRaises(UnsupportedSchemaVersionError):
            self.bridge.migrate_record({"tick_id": "BAD", "schema_version": "v99"}, config_hash="cfg-x")


if __name__ == "__main__":
    unittest.main()
