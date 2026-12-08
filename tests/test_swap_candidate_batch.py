"""Unit tests for the multi-stove swap candidate batch coordinator.

Covers:
- same-contract computation for every stove in a decision batch;
- deterministic eligibility adjudication (OOD / low confidence / empty window);
- in-flight contract upgrade/rollback handling (rescreen vs pending recompute),
  including the rule that a stove losing qualification under new rules is never
  recommended on its stale conclusion;
- idempotent WAL delivery where retries never double-book an already booked stove.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from blast_stove_feats.pipeline import StoveFeaturePipeline
from blast_stove_feats.swap_candidate_batch import (
    CandidateDisposition,
    EligibilityPolicy,
    StoveCandidateRequest,
    SwapCandidateBatchCoordinator,
)


def _healthy_tick(stove_id: str, ts: str = "2026-12-06T08:20:00Z", **overrides) -> dict:
    payload = {
        "tick_id": f"{stove_id}-t1",
        "schema_version": "v3",
        "stove_id": stove_id,
        "phase": "BOTTLED",
        "timestamp": ts,
        "dome_temp_c": 1350.0,
        "checker_upper_c": 1245.0,
        "checker_lower_c": 330.0,
        "blast_pressure_kpa": 410.0,
        "blast_flow_km3h": 312.0,
        "gas_calorific_kj": 3345.0,
    }
    payload.update(overrides)
    return payload


def _ood_tick(stove_id: str) -> dict:
    return _healthy_tick(
        stove_id,
        dome_temp_c=1980.0,
        checker_upper_c=1620.0,
        checker_lower_c=742.0,
        blast_pressure_kpa=720.0,
        blast_flow_km3h=505.0,
    )


class TestSwapCandidateBatch(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_path = self.tmp_path / "candidates.sqlite3"
        self.pipeline = StoveFeaturePipeline(db_path=self.db_path)
        self.decision_ts = "2026-12-06T08:30:00Z"

    def tearDown(self) -> None:
        self.pipeline.close()
        self.tmp_dir.cleanup()

    def _candidates(self) -> list[dict]:
        return [
            {"stove_id": "BF2-S1", "ticks": [_healthy_tick("BF2-S1")]},
            {"stove_id": "BF2-S2", "ticks": [_healthy_tick("BF2-S2", dome_temp_c=1348.0)]},
            {"stove_id": "BF2-S3", "ticks": [_ood_tick("BF2-S3")]},
        ]

    def test_all_stoves_computed_under_one_pinned_contract(self) -> None:
        report = self.pipeline.build_swap_candidate_batch(
            stove_candidates=self._candidates(),
            decision_ts=self.decision_ts,
            persist=False,
        )
        self.assertEqual(len(report["candidates"]), 3)
        pinned_hash = report["pinned_config_hash"]
        for cand in report["candidates"]:
            self.assertEqual(cand["config_hash"], pinned_hash)
            self.assertEqual(cand["contract_version"], report["pinned_contract_version"])
            self.assertEqual(cand["computed_under_config_hash"], pinned_hash)
        self.assertEqual(report["comparable_stove_ids"], ["BF2-S1", "BF2-S2"])
        self.assertEqual(report["excluded_stove_ids"], ["BF2-S3"])
        s3 = next(c for c in report["candidates"] if c["stove_id"] == "BF2-S3")
        self.assertEqual(s3["disposition"], CandidateDisposition.EXCLUDED_OOD)
        self.assertTrue(s3["ood_rejected"])

    def test_deterministic_batch_id_is_stable_for_same_decision_point(self) -> None:
        ids = [
            SwapCandidateBatchCoordinator.derive_batch_id("BF2", self.decision_ts, ["BF2-S1", "BF2-S2"]),
            SwapCandidateBatchCoordinator.derive_batch_id("BF2", self.decision_ts, ["BF2-S2", "BF2-S1"]),
        ]
        self.assertEqual(ids[0], ids[1])
        other = SwapCandidateBatchCoordinator.derive_batch_id("BF2", "2026-12-06T09:30:00Z", ["BF2-S1", "BF2-S2"])
        self.assertNotEqual(ids[0], other)

    def test_empty_window_candidate_is_excluded(self) -> None:
        # A tick at/after the decision point is causally dropped -> empty window.
        future_only = [
            {
                "stove_id": "BF2-S9",
                "ticks": [_healthy_tick("BF2-S9", ts="2026-12-06T08:31:00Z")],
            }
        ]
        report = self.pipeline.build_swap_candidate_batch(
            stove_candidates=future_only,
            decision_ts=self.decision_ts,
            persist=False,
        )
        cand = report["candidates"][0]
        self.assertEqual(cand["disposition"], CandidateDisposition.EXCLUDED_EMPTY_WINDOW)
        self.assertEqual(cand["accepted_tick_count"], 0)
        self.assertEqual(cand["dropped_future_count"], 1)
        self.assertEqual(report["comparable_stove_ids"], [])

    def test_low_confidence_policy_floor_excludes_candidate(self) -> None:
        # An over-strict policy object fails validation.
        with self.assertRaises(ValueError):
            EligibilityPolicy(min_effective_confidence=1.5).validate()
        # Baseline-only (open-circuit dome + no adjacent proxy) confidence is the baseline weight.
        outage_tick = _healthy_tick("BF2-S7")
        outage_tick["dome_temp_c"] = -999.0
        outage_tick.pop("adjacent_dome_c", None)
        report = self.pipeline.build_swap_candidate_batch(
            stove_candidates=[{"stove_id": "BF2-S7", "ticks": [outage_tick]}],
            decision_ts=self.decision_ts,
            policy=EligibilityPolicy(min_effective_confidence=0.9),
            persist=False,
        )
        cand = report["candidates"][0]
        self.assertEqual(cand["disposition"], CandidateDisposition.EXCLUDED_LOW_CONFIDENCE)
        self.assertLess(cand["effective_confidence"], 0.9)

    def test_idempotent_delivery_never_double_books_stoves(self) -> None:
        candidates = self._candidates()
        first = self.pipeline.build_swap_candidate_batch(
            stove_candidates=candidates,
            decision_ts=self.decision_ts,
            batch_id="batch-idem-1",
        )
        self.assertTrue(first["persisted"])
        self.assertFalse(first["idempotent_replay"])
        self.assertEqual(sorted(first["newly_booked_stove_ids"]), ["BF2-S1", "BF2-S2", "BF2-S3"])

        second = self.pipeline.build_swap_candidate_batch(
            stove_candidates=candidates,
            decision_ts=self.decision_ts,
            batch_id="batch-idem-1",
        )
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(second["newly_booked_stove_ids"], [])
        self.assertEqual(sorted(second["already_booked_stove_ids"]), ["BF2-S1", "BF2-S2", "BF2-S3"])

        # A partial retry (interrupted after the first booking) must only book the missing stoves.
        partial = self.pipeline.build_swap_candidate_batch(
            stove_candidates=[{"stove_id": "BF2-S1", "ticks": [_healthy_tick("BF2-S1")]}],
            decision_ts=self.decision_ts,
            batch_id="batch-partial-1",
        )
        self.assertEqual(partial["newly_booked_stove_ids"], ["BF2-S1"])
        resumed = self.pipeline.build_swap_candidate_batch(
            stove_candidates=[
                {"stove_id": "BF2-S1", "ticks": [_healthy_tick("BF2-S1")]},
                {"stove_id": "BF2-S2", "ticks": [_healthy_tick("BF2-S2")]},
            ],
            decision_ts=self.decision_ts,
            batch_id="batch-partial-1",
        )
        self.assertEqual(resumed["newly_booked_stove_ids"], ["BF2-S2"])
        self.assertEqual(resumed["already_booked_stove_ids"], ["BF2-S1"])

        stored = self.pipeline.fetch_swap_candidate_batch("batch-partial-1")
        self.assertIsNotNone(stored)
        self.assertEqual(sorted(b["stove_id"] for b in stored["bookings"]), ["BF2-S1", "BF2-S2"])

    def test_in_flight_contract_change_excludes_newly_disqualified_stove(self) -> None:
        """A stove that loses qualification under a new contract must not survive on stale output."""
        coordinator = self.pipeline.candidate_coordinator
        pinned = self.pipeline.contract_vault.get_active_contract()

        # Build two healthy candidates under the pinned contract.
        reqs = [
            StoveCandidateRequest.from_mapping({"stove_id": "BF2-S1", "ticks": [_healthy_tick("BF2-S1")]}),
            StoveCandidateRequest.from_mapping({"stove_id": "BF2-S2", "ticks": [_healthy_tick("BF2-S2")]}),
        ]
        # Featurize the first stove, then mutate the contract mid-flight before stove two.
        self.pipeline._batch_decision_ts = self.decision_ts
        self.pipeline._batch_furnace_id = "BF2"
        frame1 = self.pipeline._featurize_candidate_stove(reqs[0], pinned, 1800)
        verdict1 = coordinator.adjudicate(frame1, EligibilityPolicy())
        cand1 = self._candidate_from_frame(reqs[0].stove_id, frame1, verdict1, pinned)

        # Tighten the OOD z-norm limit so ordinary healthy readings now fail the new gate.
        receipt = self.pipeline.contract_vault.upgrade_contract(
            expected_version=pinned.version,
            patch={"ood_z_norm_limit": 0.05},
            note="Tighten OOD gate mid-flight",
        )
        active = self.pipeline.contract_vault.get_active_contract()
        self.assertEqual(active.version, receipt.new_version)

        frame2 = self.pipeline._featurize_candidate_stove(reqs[1], pinned, 1800)
        verdict2 = coordinator.adjudicate(frame2, EligibilityPolicy())
        cand2 = self._candidate_from_frame(reqs[1].stove_id, frame2, verdict2, pinned)

        # The already-computed healthy stove is re-screened and must be excluded under the new rules.
        resc1 = coordinator._handle_skew(cand1, active)
        self.assertEqual(resc1.disposition, CandidateDisposition.EXCLUDED_IN_FLIGHT_RULE)
        self.assertFalse(resc1.eligible)
        self.assertIn("CANDIDATE_IN_FLIGHT_DISQUALIFIED", resc1.reason_codes)

        # The skew handler is symmetric for the second computed stove.
        resc2 = coordinator._handle_skew(cand2, active)
        self.assertEqual(resc2.disposition, CandidateDisposition.EXCLUDED_IN_FLIGHT_RULE)

        # Nothing is comparable: stale conclusions can never be recommended after disqualification.
        self.assertEqual(
            [c for c in (resc1, resc2) if c.comparable],
            [],
        )

    def test_in_flight_change_marks_uncomputed_stove_pending_recompute(self) -> None:
        coordinator = self.pipeline.candidate_coordinator
        pinned = self.pipeline.contract_vault.get_active_contract()
        empty_frame = {
            "furnace_id": "BF2",
            "decision_ts_utc": self.decision_ts,
            "contract_version": pinned.version,
            "config_hash": pinned.config_hash,
            "accepted_tick_count": 0,
            "dropped_future_count": 1,
            "dropped_stale_count": 0,
            "reason_codes": ["NO_CAUSAL_TICKS_IN_WINDOW"],
            "outage_resolution": {},
            "feature_digest": "digest-empty",
        }
        verdict = coordinator.adjudicate(empty_frame, EligibilityPolicy())
        cand = self._candidate_from_frame("BF2-S8", empty_frame, verdict, pinned)
        self.assertEqual(cand.disposition, CandidateDisposition.EXCLUDED_EMPTY_WINDOW)

        self.pipeline.contract_vault.upgrade_contract(
            expected_version=pinned.version,
            patch={"calibration_temperature": 1.9},
            note="Recalibrate mid-flight",
        )
        active = self.pipeline.contract_vault.get_active_contract()
        handled = coordinator._handle_skew(cand, active)
        self.assertEqual(handled.disposition, CandidateDisposition.PENDING_RECOMPUTE)
        self.assertIn("CANDIDATE_PENDING_RECOMPUTE", handled.reason_codes)

    def test_rescreen_keeps_still_qualified_stove_as_partial_comparable(self) -> None:
        """If the contract changes but the stove still passes the new gate, deliver it as PARTIAL."""
        coordinator = self.pipeline.candidate_coordinator
        pinned = self.pipeline.contract_vault.get_active_contract()
        req = StoveCandidateRequest.from_mapping(
            {"stove_id": "BF2-S1", "ticks": [_healthy_tick("BF2-S1")]}
        )
        self.pipeline._batch_decision_ts = self.decision_ts
        self.pipeline._batch_furnace_id = "BF2"
        frame = self.pipeline._featurize_candidate_stove(req, pinned, 1800)
        verdict = coordinator.adjudicate(frame, EligibilityPolicy())
        cand = self._candidate_from_frame("BF2-S1", frame, verdict, pinned)

        # Loosen (not tighten) the OOD gate: healthy stove remains qualified under new rules.
        self.pipeline.contract_vault.upgrade_contract(
            expected_version=pinned.version,
            patch={"ood_z_norm_limit": 9.9, "ood_energy_threshold": 5.0},
            note="Loosen OOD gate mid-flight",
        )
        active = self.pipeline.contract_vault.get_active_contract()
        handled = coordinator._handle_skew(cand, active)
        self.assertEqual(handled.disposition, CandidateDisposition.COMPARABLE_PARTIAL)
        self.assertTrue(handled.comparable)
        self.assertIn("CANDIDATE_RESCREENED_PARTIAL", handled.reason_codes)

    def test_full_batch_detects_skew_and_reports_disposition_basis(self) -> None:
        """End-to-end build where a contract change lands between two stoves."""
        coordinator = self.pipeline.candidate_coordinator
        original_probe = coordinator._contract_change_probe
        pinned = self.pipeline.contract_vault.get_active_contract()
        call = {"n": 0}
        upgraded = {"done": False}

        def flapping_probe():
            call["n"] += 1
            # Probe 1 = pin; probe 2 = stove-1 pre-compute reads the pinned contract again;
            # probe 3 is the post-stove-1 skew check where the upgrade becomes visible.
            if call["n"] <= 2:
                return pinned
            if not upgraded["done"]:
                upgraded["done"] = True
                self.pipeline.contract_vault.upgrade_contract(
                    expected_version=pinned.version,
                    patch={"ood_z_norm_limit": 0.05},
                    note="Tighten during batch",
                )
            return self.pipeline.contract_vault.get_active_contract()

        coordinator._contract_change_probe = flapping_probe
        try:
            report = self.pipeline.build_swap_candidate_batch(
                stove_candidates=[
                    {"stove_id": "BF2-S1", "ticks": [_healthy_tick("BF2-S1")]},
                    {"stove_id": "BF2-S2", "ticks": [_healthy_tick("BF2-S2")]},
                ],
                decision_ts=self.decision_ts,
                persist=False,
            )
        finally:
            coordinator._contract_change_probe = original_probe

        self.assertTrue(report["contract_changed_in_flight"])
        self.assertIn("BATCH_CONTRACT_SKEW_DETECTED", report["reason_codes"])
        self.assertEqual(len(report["skew_events"]), 1)
        self.assertEqual(report["skew_events"][0]["detected_after_stove"], "BF2-S1")
        # Every stove was computed under the pinned contract hash.
        for cand in report["candidates"]:
            self.assertEqual(cand["computed_under_config_hash"], pinned.config_hash)

        by_stove = {c["stove_id"]: c for c in report["candidates"]}
        # The change is detected on S1's post-compute skew probe. Both stoves were built
        # under the pinned contract but their stale conclusions are re-screened against the
        # tightened gate and excluded: neither is recommended on an outdated qualification.
        for stove_id in ("BF2-S1", "BF2-S2"):
            self.assertEqual(by_stove[stove_id]["disposition"], CandidateDisposition.EXCLUDED_IN_FLIGHT_RULE)
            self.assertIn("CANDIDATE_IN_FLIGHT_DISQUALIFIED", by_stove[stove_id]["reason_codes"])
        self.assertEqual(report["comparable_stove_ids"], [])
        self.assertEqual(
            report["disposition_summary"].get(CandidateDisposition.EXCLUDED_IN_FLIGHT_RULE),
            2,
        )

    @staticmethod
    def _candidate_from_frame(stove_id, frame, verdict, pinned) :
        from blast_stove_feats.swap_candidate_batch import StoveCandidate
        outage = frame.get("outage_resolution") or {}
        return StoveCandidate(
            stove_id=stove_id,
            furnace_id=str(frame.get("furnace_id") or "BF2"),
            decision_ts_utc=str(frame.get("decision_ts_utc") or ""),
            contract_version=int(frame.get("contract_version") or pinned.version),
            config_hash=str(frame.get("config_hash") or pinned.config_hash),
            eligible=verdict.eligible,
            disposition=verdict.disposition,
            reason_codes=tuple(frame.get("reason_codes") or ()) + verdict.reason_codes,
            effective_confidence=float(outage.get("effective_confidence") or 0.0),
            calibrated_swap_prob=float(outage.get("calibrated_swap_prob") or 0.0),
            ood_rejected=bool(outage.get("ood_rejected")),
            accepted_tick_count=int(frame.get("accepted_tick_count") or 0),
            dropped_future_count=int(frame.get("dropped_future_count") or 0),
            dropped_stale_count=int(frame.get("dropped_stale_count") or 0),
            feature_digest=str(frame.get("feature_digest") or ""),
            feature_frame=frame,
            computed_under_config_hash=pinned.config_hash,
            computed_under_version=pinned.version,
        )


if __name__ == "__main__":
    unittest.main()
