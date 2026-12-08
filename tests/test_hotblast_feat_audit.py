"""Unit tests for hotblast_feat_audit hash chain verification and atomic JSON export."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from blast_stove_feats.hotblast_feat_audit import GENESIS_PROVENANCE_HASH, HotblastFeatAudit
from blast_stove_feats.stove_wal_db import StoveWalDatabase


class TestHotblastFeatAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.auditor = HotblastFeatAudit()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_sha256_chain_tamper_detection(self) -> None:
        e1 = self.auditor.record_provenance(
            event_id="ev-1",
            stove_id="BF2-S1",
            decision_ts_utc="2026-12-06T08:30:00Z",
            config_hash="cfg-1",
            feature_digest="fd-1",
            tiers_summary={"dome_temp_c": "LIVE_SENSOR"},
            ood_rejected=False,
        )
        e2 = self.auditor.record_provenance(
            event_id="ev-2",
            stove_id="BF2-S2",
            decision_ts_utc="2026-12-06T08:35:00Z",
            config_hash="cfg-1",
            feature_digest="fd-2",
            tiers_summary={"dome_temp_c": "ADJACENT_PROXY"},
            ood_rejected=False,
        )
        self.assertEqual(e1.prev_hash, GENESIS_PROVENANCE_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)

        ok_report = self.auditor.verify_chain()
        self.assertTrue(ok_report.valid)
        self.assertEqual(ok_report.total_entries, 2)

        tampered = [
            e1.to_dict(),
            {**e2.to_dict(), "feature_digest": "fd-tampered"},
        ]
        bad_report = self.auditor.verify_chain(tampered)
        self.assertFalse(bad_report.valid)
        self.assertEqual(bad_report.broken_seq, 2)
        self.assertIn("ENTRY_HASH_TAMPERED", bad_report.reason)

    def test_atomic_fsync_os_replace_json_export(self) -> None:
        self.auditor.record_provenance(
            event_id="ev-exp-1",
            stove_id="BF2-S1",
            decision_ts_utc="2026-12-06T08:40:00Z",
            config_hash="cfg-exp",
            feature_digest="fd-exp",
            tiers_summary={"dome_temp_c": "LIVE_SENSOR"},
            ood_rejected=False,
        )
        out_path = self.tmp_path / "exports" / "audit.json"
        receipt = self.auditor.export_atomic_json(out_path, config_hash="cfg-exp")
        self.assertTrue(out_path.is_file())
        self.assertTrue(receipt.chain_valid)
        self.assertEqual(receipt.entries_exported, 1)

        # Verify no leftover .tmp files remain after atomic os.replace
        leftovers = [p for p in out_path.parent.iterdir() if p.suffix == ".tmp"]
        self.assertEqual(leftovers, [])

        # Overwrite atomically with second export
        self.auditor.record_provenance(
            event_id="ev-exp-2",
            stove_id="BF2-S3",
            decision_ts_utc="2026-12-06T08:45:00Z",
            config_hash="cfg-exp",
            feature_digest="fd-exp-2",
            tiers_summary={"dome_temp_c": "STOVE_BASELINE"},
            ood_rejected=True,
        )
        receipt2 = self.auditor.export_atomic_json(out_path, config_hash="cfg-exp")
        self.assertEqual(receipt2.entries_exported, 2)
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["total_entries"], 2)
        self.assertTrue(loaded["chain_valid"])

    def test_empty_chain_verification_safe(self) -> None:
        report = self.auditor.verify_chain()
        self.assertTrue(report.valid)
        self.assertEqual(report.reason, "EMPTY_CHAIN")
        self.assertEqual(report.head_hash, GENESIS_PROVENANCE_HASH)

    def test_prev_hash_break_detected(self) -> None:
        e1 = self.auditor.record_provenance("e1", "S1", "2026-12-06T08:00:00Z", "c1", "f1", {}, False)
        e2 = self.auditor.record_provenance("e2", "S2", "2026-12-06T08:05:00Z", "c1", "f2", {}, False)
        broken = [e1.to_dict(), {**e2.to_dict(), "prev_hash": "f" * 64}]
        report = self.auditor.verify_chain(broken)
        self.assertFalse(report.valid)
        self.assertEqual(report.broken_seq, 2)
        self.assertIn("PREV_HASH_MISMATCH", report.reason)

    def test_config_hash_summary_cache_hit_and_invalidation(self) -> None:
        self.auditor.record_provenance("e1", "S1", "2026-12-06T08:00:00Z", "cfg-A", "f1", {}, False)
        s1 = self.auditor.summarize_provenance("cfg-A")
        s2 = self.auditor.summarize_provenance("cfg-A")
        self.assertFalse(s1["cache_hit"])
        self.assertTrue(s2["cache_hit"])

        self.auditor.invalidate_cache("cfg-B")
        s3 = self.auditor.summarize_provenance("cfg-B")
        self.assertFalse(s3["cache_hit"])
        self.assertEqual(s3["matching_config_entries"], 0)

    def test_wal_db_backed_audit_chain_persists(self) -> None:
        db = StoveWalDatabase(self.tmp_path / "audit_wal.sqlite3")
        try:
            wal_auditor = HotblastFeatAudit(db=db)
            wal_auditor.record_provenance("w1", "BF2-S1", "2026-12-06T08:10:00Z", "c-wal", "d1", {"dome_temp_c": "LIVE_SENSOR"}, False)
            wal_auditor.record_provenance("w2", "BF2-S2", "2026-12-06T08:15:00Z", "c-wal", "d2", {"dome_temp_c": "ADJACENT_PROXY"}, True)
            rep = wal_auditor.verify_chain()
            self.assertTrue(rep.valid)
            self.assertEqual(rep.total_entries, 2)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
