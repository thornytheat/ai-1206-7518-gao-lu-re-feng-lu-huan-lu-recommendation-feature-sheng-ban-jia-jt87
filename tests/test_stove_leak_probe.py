"""Unit tests for stove_leak_probe causal leakage, PSI drift, and safe empty/negative buckets."""

from __future__ import annotations

import math
import unittest

from blast_stove_feats.stove_leak_probe import StoveLeakProbe


class TestStoveLeakProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = StoveLeakProbe(psi_alert_threshold=0.25)

    def test_empty_slice_and_all_negative_bucket_safe(self) -> None:
        samples = [
            {
                "sample_id": "N1",
                "stove_id": "BF2-S4",
                "slice_key": "neg_only_bucket",
                "decision_ts_utc": "2026-12-06T08:30:00Z",
                "max_input_tick_ts_utc": "2026-12-06T08:25:00Z",
                "raw_fields": {"dome_temp_c": 1255.0},
                "features": {"dome_temp_c": 1255.0},
                "predicted_prob": 0.15,
                "label": 0,
            },
            {
                "sample_id": "N2",
                "stove_id": "BF3-S2",
                "slice_key": "neg_only_bucket",
                "decision_ts_utc": "2026-12-06T08:30:00Z",
                "max_input_tick_ts_utc": "2026-12-06T08:26:00Z",
                "raw_fields": {"dome_temp_c": 1249.0},
                "features": {"dome_temp_c": 1249.0},
                "predicted_prob": 0.20,
                "label": 0,
            },
        ]
        report = self.probe.run_probe(
            samples,
            explicit_empty_slices=["empty_reserve_bucket"],
        )
        by_name = {s.slice_name: s for s in report.slice_reports}
        self.assertEqual(by_name["empty_reserve_bucket"].status_code, "EMPTY_SLICE")
        self.assertEqual(by_name["empty_reserve_bucket"].pr_auc, 0.0)
        self.assertEqual(by_name["empty_reserve_bucket"].ndcg_at_3, 0.0)

        self.assertEqual(by_name["neg_only_bucket"].status_code, "ALL_NEGATIVE_BUCKET")
        self.assertEqual(by_name["neg_only_bucket"].pr_auc, 0.0)
        self.assertEqual(by_name["neg_only_bucket"].ndcg_at_3, 0.0)
        self.assertTrue(math.isfinite(by_name["neg_only_bucket"].ece))

    def test_causal_timestamp_violation_flagged(self) -> None:
        leaked = [
            {
                "sample_id": "LEAK-TS",
                "stove_id": "BF2-S1",
                "slice_key": "main",
                "decision_ts_utc": "2026-12-06T08:30:00Z",
                "max_input_tick_ts_utc": "2026-12-06T08:31:00Z",
                "raw_fields": {"dome_temp_c": 1340.0},
                "features": {"dome_temp_c": 1340.0},
                "predicted_prob": 0.85,
                "label": 1,
            }
        ]
        report = self.probe.run_probe(leaked)
        self.assertTrue(report.leakage_detected)
        self.assertEqual(report.overall_status, "LEAKAGE_DETECTED")
        self.assertIn("LEAK-TS", report.causal_violation_ids)

    def test_forbidden_future_field_flagged(self) -> None:
        leaked = [
            {
                "sample_id": "LEAK-FIELD",
                "stove_id": "BF2-S2",
                "slice_key": "main",
                "decision_ts_utc": "2026-12-06T08:30:00Z",
                "max_input_tick_ts_utc": "2026-12-06T08:25:00Z",
                "raw_fields": {"dome_temp_c": 1345.0, "post_swap_drop_rate": 4.2},
                "features": {"dome_temp_c": 1345.0},
                "predicted_prob": 0.90,
                "label": 1,
            }
        ]
        report = self.probe.run_probe(leaked)
        self.assertTrue(report.leakage_detected)
        self.assertIn("LEAK-FIELD", report.forbidden_field_hits)

    def test_psi_drift_alert_triggered_on_shifted_distribution(self) -> None:
        ref = {"dome_temp_c": [1260.0, 1270.0, 1280.0, 1290.0, 1300.0]}
        shifted = [
            {
                "sample_id": f"D{i}",
                "stove_id": "BF2-S1",
                "slice_key": "main",
                "decision_ts_utc": "2026-12-06T08:30:00Z",
                "max_input_tick_ts_utc": "2026-12-06T08:20:00Z",
                "raw_fields": {},
                "features": {"dome_temp_c": 1410.0 + i},
                "predicted_prob": 0.8,
                "label": 1 if i % 2 == 0 else 0,
            }
            for i in range(6)
        ]
        report = self.probe.run_probe(shifted, reference_features=ref)
        self.assertTrue(report.drift_alert)
        self.assertGreater(report.max_psi, 0.25)
        self.assertEqual(report.overall_status, "DRIFT_ALERT")

    def test_identical_distribution_zero_psi_and_pass(self) -> None:
        vals = [1280.0, 1300.0, 1320.0, 1340.0, 1360.0]
        samples = [
            {
                "sample_id": f"OK{i}",
                "stove_id": "BF2-S1",
                "slice_key": "main",
                "decision_ts_utc": "2026-12-06T08:30:00Z",
                "max_input_tick_ts_utc": "2026-12-06T08:20:00Z",
                "raw_fields": {},
                "features": {"dome_temp_c": val},
                "predicted_prob": 0.9 if val >= 1320.0 else 0.1,
                "label": 1 if val >= 1320.0 else 0,
            }
            for i, val in enumerate(vals)
        ]
        report = self.probe.run_probe(samples, reference_features={"dome_temp_c": vals})
        self.assertFalse(report.drift_alert)
        self.assertEqual(report.psi_by_feature["dome_temp_c"], 0.0)
        self.assertEqual(report.overall_status, "PASS")
        self.assertEqual(report.slice_reports[0].pr_auc, 1.0)
        self.assertEqual(report.slice_reports[0].ndcg_at_3, 1.0)

    def test_all_positive_bucket_safe(self) -> None:
        samples = [
            {
                "sample_id": "P1",
                "stove_id": "BF2-S1",
                "slice_key": "pos_only",
                "decision_ts_utc": "2026-12-06T08:30:00Z",
                "max_input_tick_ts_utc": "2026-12-06T08:25:00Z",
                "raw_fields": {},
                "features": {"dome_temp_c": 1350.0},
                "predicted_prob": 0.92,
                "label": 1,
            }
        ]
        report = self.probe.run_probe(samples)
        self.assertEqual(report.slice_reports[0].status_code, "ALL_POSITIVE_BUCKET")
        self.assertEqual(report.slice_reports[0].pr_auc, 1.0)


if __name__ == "__main__":
    unittest.main()
