"""Unit tests for stove_stream_guard causal cutoffs and timezone normalization."""

from __future__ import annotations

import unittest

from blast_stove_feats.stove_stream_guard import (
    CausalTimestampError,
    StoveStreamGuard,
    parse_utc_epoch,
)


class TestStoveStreamGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = StoveStreamGuard()
        self.decision_ts = "2026-12-06T08:30:00Z"
        self.base_ticks = [
            {
                "tick_id": "T1",
                "stove_id": "BF2-S2",
                "phase": "BOTTLED",
                "timestamp": "2026-12-06T08:10:00Z",
                "dome_temp_c": 1348.0,
            },
            {
                "tick_id": "T2",
                "stove_id": "BF2-S2",
                "phase": "BOTTLED",
                "timestamp": "2026-12-06T16:20:00+08:00",
                "dome_temp_c": 1350.0,
            },
            {
                "tick_id": "T3",
                "stove_id": "BF2-S2",
                "phase": "BOTTLED",
                "timestamp": "2026-12-06T08:26:00Z",
                "dome_temp_c": 1352.0,
            },
        ]

    def test_future_records_never_mutate_historical_features(self) -> None:
        future_augmented = list(self.base_ticks) + [
            {
                "tick_id": "T_AT_BOUNDARY",
                "stove_id": "BF2-S2",
                "phase": "ON_BLAST",
                "timestamp": "2026-12-06T08:30:00Z",
                "dome_temp_c": 980.0,
                "post_swap_drop_rate": 9.9,
            },
            {
                "tick_id": "T_FUTURE",
                "stove_id": "BF2-S2",
                "phase": "ON_BLAST",
                "timestamp": "2026-12-06T16:42:00+08:00",
                "dome_temp_c": 850.0,
                "future_blast_temp_c": 1110.0,
            },
        ]
        res = self.guard.verify_future_immutability(
            base_ticks=self.base_ticks,
            future_augmented_ticks=future_augmented,
            decision_ts=self.decision_ts,
            stove_id="BF2-S2",
        )
        self.assertTrue(res["immutable"])
        self.assertEqual(res["base_digest"], res["augmented_digest"])
        self.assertEqual(res["base_accepted_count"], 3)
        self.assertEqual(res["augmented_dropped_future_count"], 2)

    def test_strict_boundary_tick_at_decision_ts_dropped(self) -> None:
        ticks = list(self.base_ticks) + [
            {
                "tick_id": "T_EXACT",
                "stove_id": "BF2-S2",
                "timestamp": "2026-12-06T16:30:00+08:00",
                "dome_temp_c": 1200.0,
            }
        ]
        report = self.guard.filter_causal_stream(ticks, decision_ts=self.decision_ts, stove_id="BF2-S2")
        self.assertEqual(report.dropped_future_count, 1)
        self.assertEqual(report.dropped_tick_ids, ("T_EXACT",))
        self.assertEqual(len(report.accepted_ticks), 3)

    def test_mixed_timezone_and_out_of_order_determinism(self) -> None:
        reversed_ticks = list(reversed(self.base_ticks))
        r1 = self.guard.filter_causal_stream(self.base_ticks, decision_ts=self.decision_ts, stove_id="BF2-S2")
        r2 = self.guard.filter_causal_stream(reversed_ticks, decision_ts=self.decision_ts, stove_id="BF2-S2")
        self.assertEqual(r1.causal_digest, r2.causal_digest)
        self.assertEqual([t.tick_id for t in r1.accepted_ticks], ["T1", "T2", "T3"])
        ep_z, _ = parse_utc_epoch("2026-12-06T08:20:00Z")
        ep_plus8, _ = parse_utc_epoch("2026-12-06T16:20:00+08:00")
        self.assertEqual(ep_z, ep_plus8)

    def test_forbidden_future_fields_stripped_from_pre_cutoff_ticks(self) -> None:
        dirty = [
            {
                "tick_id": "T_DIRTY",
                "stove_id": "BF2-S2",
                "timestamp": "2026-12-06T08:25:00Z",
                "dome_temp_c": 1349.0,
                "post_swap_drop_rate": 5.4,
                "future_label_temp": 1190.0,
                "future_custom_signal": 7.7,
            }
        ]
        report = self.guard.filter_causal_stream(dirty, decision_ts=self.decision_ts, stove_id="BF2-S2")
        self.assertEqual(len(report.accepted_ticks), 1)
        payload = report.accepted_ticks[0].payload
        self.assertNotIn("post_swap_drop_rate", payload)
        self.assertNotIn("future_label_temp", payload)
        self.assertNotIn("future_custom_signal", payload)
        self.assertIn("FUTURE_LEAK_STRIPPED", report.reason_codes)

    def test_pre_horizon_stale_ticks_excluded(self) -> None:
        ticks = list(self.base_ticks) + [
            {
                "tick_id": "T_OLD",
                "stove_id": "BF2-S2",
                "timestamp": "2026-12-06T07:00:00Z",
                "dome_temp_c": 1280.0,
            }
        ]
        report = self.guard.filter_causal_stream(
            ticks, decision_ts=self.decision_ts, horizon_seconds=1800, stove_id="BF2-S2"
        )
        self.assertEqual(report.dropped_stale_count, 1)
        self.assertIn("STALE_PRE_HORIZON_DROPPED", report.reason_codes)
        self.assertAlmostEqual(report.window_summaries["window_30m"].cooling_slope_c_per_min or 0.0, 0.24489796, places=6)

    def test_invalid_timestamp_or_horizon_raises(self) -> None:
        with self.assertRaises(CausalTimestampError):
            self.guard.filter_causal_stream(
                [{"tick_id": "BAD", "timestamp": "not-a-ts"}],
                decision_ts=self.decision_ts,
            )
        with self.assertRaises(ValueError):
            self.guard.filter_causal_stream(self.base_ticks, decision_ts=self.decision_ts, horizon_seconds=0)


if __name__ == "__main__":
    unittest.main()
