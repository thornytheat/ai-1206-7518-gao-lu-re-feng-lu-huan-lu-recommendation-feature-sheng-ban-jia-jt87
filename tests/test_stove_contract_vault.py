"""Unit tests for stove_contract_vault WAL optimistic locking, cache invalidation, and path fallback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from blast_stove_feats.checker_schema_bridge import CheckerSchemaBridge, CyclicFeatureGraphError
from blast_stove_feats.hotblast_feat_audit import HotblastFeatAudit
from blast_stove_feats.stove_contract_vault import StaleContractSubmissionError, StoveContractVault
from blast_stove_feats.thermo_outage_fallback import ThermoOutageResolver


class TestStoveContractVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.bridge = CheckerSchemaBridge()
        self.resolver = ThermoOutageResolver()
        self.auditor = HotblastFeatAudit()
        self.db_path = self.tmp_path / "vault.sqlite3"
        self.vault = StoveContractVault(
            db_path=self.db_path,
            bridge=self.bridge,
            resolver=self.resolver,
            auditor=self.auditor,
        )
        self.auditor.bind_db(self.vault.db)

    def tearDown(self) -> None:
        self.vault.close()
        self.tmp_dir.cleanup()

    def test_optimistic_lock_and_unwritable_path_fallback(self) -> None:
        active = self.vault.get_active_contract()
        self.assertEqual(active.version, 1)
        self.assertFalse(self.vault.degraded_db)

        # Blocker regular file prevents creating child directory or SQLite file beneath it
        blocker = self.tmp_path / "blocker_file"
        blocker.write_text("occupied-regular-file", encoding="utf-8")
        unwritable_target = blocker / "nested.sqlite"

        fallback_vault = StoveContractVault(db_path=unwritable_target)
        try:
            self.assertTrue(fallback_vault.degraded_db)
            self.assertIsNotNone(fallback_vault.fallback_reason)
            self.assertIn("UNWRITABLE_DB_PATH", fallback_vault.fallback_reason or "")
            fb_active = fallback_vault.get_active_contract()
            self.assertEqual(fb_active.version, 1)
            receipt = fallback_vault.upgrade_contract(
                expected_version=1,
                patch={"ood_energy_threshold": -0.35},
                note="Fallback WAL upgrade",
            )
            self.assertEqual(receipt.new_version, 2)
        finally:
            fallback_vault.close()

    def test_stale_expected_version_rejected_without_mutation(self) -> None:
        receipt = self.vault.upgrade_contract(
            expected_version=1,
            patch={"ood_energy_threshold": -0.30},
            note="Advance to v2",
        )
        self.assertEqual(receipt.new_version, 2)

        with self.assertRaises(StaleContractSubmissionError) as ctx:
            self.vault.upgrade_contract(
                expected_version=1,
                patch={"ood_energy_threshold": -0.99},
                note="Stale overwrite attempt",
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.active_version, 2)
        current = self.vault.get_active_contract()
        self.assertEqual(current.version, 2)
        self.assertAlmostEqual(current.ood_energy_threshold, -0.30, places=6)

    def test_upgrade_rollback_invalidates_three_caches(self) -> None:
        v1 = self.vault.get_active_contract()
        sample_rec = {
            "tick_id": "K1",
            "stove_id": "BF2-S1",
            "schema_version": "v3",
            "dome_temp_c": 1350.0,
            "checker_upper_c": 1245.0,
            "checker_lower_c": 330.0,
            "blast_pressure_kpa": 410.0,
        }
        self.bridge.migrate_record(sample_rec, config_hash=v1.config_hash, binning_edges=v1.binning_edges)
        self.resolver.resolve_and_score(sample_rec, config_hash=v1.config_hash)
        self.auditor.summarize_provenance(v1.config_hash)

        self.assertEqual(self.bridge.cache_stats()["entries"], 1)
        self.assertEqual(self.resolver.cache_stats()["entries"], 1)
        self.assertEqual(self.auditor.cache_stats()["entries"], 1)

        up = self.vault.upgrade_contract(
            expected_version=1,
            patch={"calibration_temperature": 1.65},
            note="Tune calibration temp",
        )
        self.assertNotEqual(up.config_hash, v1.config_hash)
        self.assertEqual(
            up.invalidated_modules,
            ("checker_schema_bridge", "thermo_outage_fallback", "hotblast_feat_audit"),
        )
        self.assertEqual(self.bridge.cache_stats()["entries"], 0)
        self.assertEqual(self.resolver.cache_stats()["entries"], 0)
        self.assertEqual(self.auditor.cache_stats()["entries"], 0)

        # Warm caches on v2 then roll back to v1
        self.bridge.migrate_record(sample_rec, config_hash=up.config_hash)
        self.resolver.resolve_and_score(sample_rec, config_hash=up.config_hash)
        self.auditor.summarize_provenance(up.config_hash)

        rb = self.vault.rollback_contract(expected_version=2, target_version=1, note="Rollback to v1")
        self.assertEqual(rb.new_version, 3)
        self.assertEqual(rb.config_hash, v1.config_hash)
        self.assertEqual(self.bridge.cache_stats()["entries"], 0)
        self.assertEqual(self.resolver.cache_stats()["entries"], 0)
        self.assertEqual(self.auditor.cache_stats()["entries"], 0)

    def test_cyclic_derived_dag_rejected_before_commit(self) -> None:
        bad_dag = [
            {"name": "x", "dependencies": ["y"], "op": "sum"},
            {"name": "y", "dependencies": ["x"], "op": "sum"},
        ]
        with self.assertRaises(CyclicFeatureGraphError):
            self.vault.upgrade_contract(expected_version=1, patch={"derived_dag": bad_dag})
        self.assertEqual(self.vault.get_active_contract().version, 1)

    def test_rollback_to_missing_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.vault.rollback_contract(expected_version=1, target_version=99)

    def test_persisted_contract_survives_reopen(self) -> None:
        self.vault.upgrade_contract(expected_version=1, patch={"ood_z_norm_limit": 7.5})
        self.vault.close()

        reopened = StoveContractVault(db_path=self.db_path)
        try:
            active = reopened.get_active_contract()
            self.assertEqual(active.version, 2)
            self.assertAlmostEqual(active.ood_z_norm_limit, 7.5, places=6)
            self.assertEqual([h.version for h in reopened.list_history()], [1, 2])
        finally:
            reopened.close()


if __name__ == "__main__":
    unittest.main()
