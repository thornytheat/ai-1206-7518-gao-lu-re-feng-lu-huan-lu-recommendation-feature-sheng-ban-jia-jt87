"""Multi-stove swap candidate batch coordinator.

Delivers every comparable stove candidate for one decision point in a single envelope,
computed against one pinned contract version. Handles contract upgrades/rollbacks that
land while a batch is in flight without waiting for a full recompute, while guaranteeing
that stoves which lose qualification under the new rules are never recommended on stale
conclusions. Persistent delivery is idempotent per (batch_id, stove_id).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Mapping, Sequence

from ..stove_contract_vault.contracts import StoveContractSnapshot
from ..stove_wal_db import StoveWalDatabase
from .contracts import (
    BATCH_REASON_CODES,
    CandidateBatchReport,
    CandidateDisposition,
    ContractSkewEvent,
    EligibilityPolicy,
    EligibilityVerdict,
    StoveCandidate,
    StoveCandidateRequest,
    BatchDeliveryReceipt,
)


# A featurize callback turns one stove slice into the same payload shape produced by
# StoveFeaturePipeline.featurize_stream under the supplied pinned contract snapshot.
StoveFeaturizer = Callable[[StoveCandidateRequest, StoveContractSnapshot, int], dict[str, Any]]


class SwapCandidateBatchCoordinator:
    """Orchestrates pinned-contract multi-stove candidate builds and idempotent delivery."""

    def __init__(
        self,
        db: StoveWalDatabase,
        featurizer: StoveFeaturizer,
        policy: EligibilityPolicy | None = None,
        contract_change_probe: Callable[[], StoveContractSnapshot] | None = None,
    ) -> None:
        self._db = db
        self._featurizer = featurizer
        self._policy = policy or EligibilityPolicy()
        self._policy.validate()
        # By default the active contract is read straight from the WAL vault.
        self._contract_change_probe = contract_change_probe

    @property
    def policy(self) -> EligibilityPolicy:
        return self._policy

    @staticmethod
    def derive_batch_id(
        furnace_id: str,
        decision_ts: str | int | float,
        stove_ids: Sequence[str],
    ) -> str:
        """Deterministic batch id so retries of the same decision point converge."""
        material = json.dumps(
            {
                "furnace_id": str(furnace_id),
                "decision_ts": str(decision_ts),
                "stove_ids": sorted(str(s) for s in stove_ids),
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return "batch-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]

    def _probe_active_contract(self) -> StoveContractSnapshot:
        if self._contract_change_probe is not None:
            return self._contract_change_probe()
        raw = self._db.get_active_contract()
        if raw is None:
            raise RuntimeError("No active stove contract found in WAL vault")
        return StoveContractSnapshot.from_mapping(raw)

    def adjudicate(
        self,
        frame: Mapping[str, Any],
        policy: EligibilityPolicy,
    ) -> EligibilityVerdict:
        """Apply deterministic qualification rules to one computed feature frame."""
        reasons: list[str] = []
        outage = frame.get("outage_resolution") or {}
        ood_rejected = bool(outage.get("ood_rejected"))
        confidence = float(outage.get("effective_confidence") or 0.0)
        accepted_ticks = int(frame.get("accepted_tick_count") or 0)

        if policy.require_causal_ticks and accepted_ticks <= 0:
            reasons.append("NO_CAUSAL_TICKS_IN_WINDOW")
            return EligibilityVerdict(
                eligible=False,
                disposition=CandidateDisposition.EXCLUDED_EMPTY_WINDOW,
                reason_codes=tuple(reasons),
            )
        if policy.reject_ood and ood_rejected:
            reasons.append("OOD_FREE_ENERGY_REJECTED")
            return EligibilityVerdict(
                eligible=False,
                disposition=CandidateDisposition.EXCLUDED_OOD,
                reason_codes=tuple(reasons),
            )
        if confidence < policy.min_effective_confidence:
            reasons.append("CANDIDATE_CONFIDENCE_BELOW_FLOOR")
            return EligibilityVerdict(
                eligible=False,
                disposition=CandidateDisposition.EXCLUDED_LOW_CONFIDENCE,
                reason_codes=tuple(reasons),
            )
        return EligibilityVerdict(
            eligible=True,
            disposition=CandidateDisposition.COMPARABLE,
            reason_codes=tuple(reasons),
        )

    def _rescreen_against_active(
        self,
        candidate: StoveCandidate,
        active: StoveContractSnapshot,
    ) -> StoveCandidate:
        """Re-check an already computed candidate against a contract that changed in flight.

        The candidate is not recomputed (that would risk missing the swap window); instead its
        observed OOD severity is re-tested against the new thresholds. A stove that fails the
        new rules is excluded and can never be recommended on its stale conclusion.
        """
        frame = candidate.feature_frame or {}
        outage = frame.get("outage_resolution") or {}
        z_norm = float(outage.get("z_norm_distance") or 0.0)
        free_energy = float(outage.get("free_energy") or 0.0)
        raw_ood = bool(outage.get("ood_rejected"))

        fails_new_rules = (
            free_energy > active.ood_energy_threshold
            or z_norm > active.ood_z_norm_limit
            or raw_ood
        )
        if fails_new_rules:
            reason_codes = tuple(
                dict.fromkeys(
                    tuple(candidate.reason_codes)
                    + ("CANDIDATE_IN_FLIGHT_DISQUALIFIED", "OOD_FREE_ENERGY_REJECTED")
                )
            )
            return StoveCandidate(
                **{**candidate.__dict__, "eligible": False,
                   "disposition": CandidateDisposition.EXCLUDED_IN_FLIGHT_RULE,
                   "reason_codes": reason_codes,
                   "detail": (
                       f"contract v{candidate.computed_under_version}->v{active.version} "
                       f"new OOD gate (tau={active.ood_energy_threshold}, zlim={active.ood_z_norm_limit})"
                   )}
            )

        reason_codes = tuple(
            dict.fromkeys(tuple(candidate.reason_codes) + ("CANDIDATE_RESCREENED_PARTIAL",))
        )
        return StoveCandidate(
            **{**candidate.__dict__, "eligible": True,
               "disposition": CandidateDisposition.COMPARABLE_PARTIAL,
               "reason_codes": reason_codes,
               "detail": (
                   f"re-screened against active v{active.version} after in-flight change "
                   f"from v{candidate.computed_under_version}; not fully recomputed"
               )}
        )

    def build_candidate_batch(
        self,
        candidates: Sequence[StoveCandidateRequest | Mapping[str, Any]],
        decision_ts: str | int | float,
        furnace_id: str = "BF2",
        horizon_seconds: int = 1800,
        batch_id: str | None = None,
        policy: EligibilityPolicy | None = None,
    ) -> CandidateBatchReport:
        """Compute every stove under one pinned contract and adjudicate the in-flight skew."""
        effective_policy = policy or self._policy
        effective_policy.validate()
        requests = [
            item if isinstance(item, StoveCandidateRequest) else StoveCandidateRequest.from_mapping(item)
            for item in candidates
        ]
        if not requests:
            raise ValueError("At least one stove candidate is required")
        stove_ids = [req.stove_id for req in requests]
        resolved_batch_id = batch_id or self.derive_batch_id(furnace_id, decision_ts, stove_ids)

        # Pin the contract once for the whole batch: same-version features for every stove.
        pinned = self._probe_active_contract()

        built: list[StoveCandidate] = []
        skew_events: list[ContractSkewEvent] = []
        changed_in_flight = False
        seen_skew_hashes: set[str] = set()
        last_completed_stove = ""

        for req in requests:
            # Pre-compute probe: a change already landed before this stove was evaluated,
            # so it has no valid old conclusion and must be recomputed under the new rules.
            active = self._probe_active_contract()
            pre_change = active.config_hash != pinned.config_hash
            if pre_change:
                changed_in_flight = True
                if active.config_hash not in seen_skew_hashes:
                    seen_skew_hashes.add(active.config_hash)
                    skew_events.append(
                        ContractSkewEvent(
                            pinned_version=pinned.version,
                            pinned_config_hash=pinned.config_hash,
                            active_version=active.version,
                            active_config_hash=active.config_hash,
                            detected_after_stove=last_completed_stove or req.stove_id,
                            action="rescreen_if_computed_else_pending_recompute",
                        )
                    )

            frame = self._featurizer(req, pinned, horizon_seconds)
            verdict = self.adjudicate(frame, effective_policy)
            outage = frame.get("outage_resolution") or {}
            candidate = StoveCandidate(
                stove_id=req.stove_id,
                furnace_id=str(frame.get("furnace_id") or furnace_id),
                decision_ts_utc=str(frame.get("decision_ts_utc") or decision_ts),
                contract_version=int(frame.get("contract_version") or pinned.version),
                config_hash=str(frame.get("config_hash") or pinned.config_hash),
                eligible=verdict.eligible,
                disposition=verdict.disposition,
                reason_codes=tuple(
                    dict.fromkeys(tuple(frame.get("reason_codes") or ()) + verdict.reason_codes)
                ),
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

            # Post-compute probe catches a change landing while this stove was being built.
            # Either way, a stove that already has an old conclusion is re-screened against
            # the new gate; a stove with no comparable frame is deferred for recompute.
            active = self._probe_active_contract()
            if active.config_hash != pinned.config_hash:
                changed_in_flight = True
                if active.config_hash not in seen_skew_hashes:
                    seen_skew_hashes.add(active.config_hash)
                    skew_events.append(
                        ContractSkewEvent(
                            pinned_version=pinned.version,
                            pinned_config_hash=pinned.config_hash,
                            active_version=active.version,
                            active_config_hash=active.config_hash,
                            detected_after_stove=req.stove_id,
                            action="rescreen_if_computed_else_pending_recompute",
                        )
                    )
                candidate = self._handle_skew(candidate, active)
            elif pre_change:
                candidate = self._handle_skew(candidate, active)
            built.append(candidate)
            last_completed_stove = req.stove_id

        active_at_delivery = self._probe_active_contract()
        if active_at_delivery.config_hash != pinned.config_hash:
            changed_in_flight = True

        return self._assemble_report(
            batch_id=resolved_batch_id,
            furnace_id=furnace_id,
            decision_ts=decision_ts,
            horizon_seconds=horizon_seconds,
            pinned=pinned,
            active=active_at_delivery,
            changed_in_flight=changed_in_flight,
            skew_events=skew_events,
            candidates=built,
        )

    def _handle_skew(
        self,
        candidate: StoveCandidate,
        active: StoveContractSnapshot,
    ) -> StoveCandidate:
        """Decide the disposition of one candidate given an in-flight contract change."""
        if candidate.disposition == CandidateDisposition.EXCLUDED_EMPTY_WINDOW:
            # Nothing was computed on the old contract; it must be built fresh under new rules.
            return StoveCandidate(
                **{**candidate.__dict__,
                   "disposition": CandidateDisposition.PENDING_RECOMPUTE,
                   "eligible": False,
                   "reason_codes": tuple(
                       dict.fromkeys(
                           tuple(candidate.reason_codes) + ("CANDIDATE_PENDING_RECOMPUTE",)
                       )
                   ),
                   "detail": f"contract changed to v{active.version} before any comparable frame existed"}
            )
        return self._rescreen_against_active(candidate, active)

    def _assemble_report(
        self,
        batch_id: str,
        furnace_id: str,
        decision_ts: str | int | float,
        horizon_seconds: int,
        pinned: StoveContractSnapshot,
        active: StoveContractSnapshot,
        changed_in_flight: bool,
        skew_events: list[ContractSkewEvent],
        candidates: list[StoveCandidate],
    ) -> CandidateBatchReport:
        comparable = [c.stove_id for c in candidates if c.comparable]
        excluded = [
            c.stove_id for c in candidates
            if not c.comparable and c.disposition != CandidateDisposition.PENDING_RECOMPUTE
        ]
        pending = [c.stove_id for c in candidates if c.disposition == CandidateDisposition.PENDING_RECOMPUTE]

        disposition_summary: dict[str, int] = {}
        reason_set: set[str] = set()
        for cand in candidates:
            disposition_summary[cand.disposition] = disposition_summary.get(cand.disposition, 0) + 1
            reason_set.update(cand.reason_codes)
        if changed_in_flight:
            reason_set.add("BATCH_CONTRACT_SKEW_DETECTED")

        decision_iso = candidates[0].decision_ts_utc if candidates else str(decision_ts)
        return CandidateBatchReport(
            batch_id=batch_id,
            furnace_id=furnace_id,
            decision_ts_utc=decision_iso,
            horizon_seconds=horizon_seconds,
            pinned_contract_version=pinned.version,
            pinned_config_hash=pinned.config_hash,
            active_contract_version_at_delivery=active.version,
            active_config_hash_at_delivery=active.config_hash,
            contract_changed_in_flight=changed_in_flight,
            skew_events=tuple(skew_events),
            candidates=tuple(candidates),
            comparable_stove_ids=tuple(comparable),
            excluded_stove_ids=tuple(excluded),
            pending_stove_ids=tuple(pending),
            disposition_summary=disposition_summary,
            reason_codes=tuple(sorted(reason_set)),
            degraded_db=self._db.degraded_db,
        )

    def deliver_batch(
        self,
        report: CandidateBatchReport,
        write_attempt: int = 1,
    ) -> BatchDeliveryReceipt:
        """Persist a built batch idempotently; retries never re-book an already booked stove."""
        header = {
            "batch_id": report.batch_id,
            "furnace_id": report.furnace_id,
            "decision_ts_utc": report.decision_ts_utc,
            "horizon_seconds": report.horizon_seconds,
            "pinned_contract_version": report.pinned_contract_version,
            "pinned_config_hash": report.pinned_config_hash,
            "active_contract_version_at_delivery": report.active_contract_version_at_delivery,
            "active_config_hash_at_delivery": report.active_config_hash_at_delivery,
            "contract_changed_in_flight": report.contract_changed_in_flight,
        }
        candidate_rows = [
            {
                "stove_id": cand.stove_id,
                "eligible": cand.eligible,
                "disposition": cand.disposition,
                "contract_version": cand.contract_version,
                "config_hash": cand.config_hash,
                "feature_digest": cand.feature_digest,
                "reason_codes": list(cand.reason_codes),
                "feature_frame": {
                    "effective_confidence": cand.effective_confidence,
                    "calibrated_swap_prob": cand.calibrated_swap_prob,
                    "ood_rejected": cand.ood_rejected,
                    "accepted_tick_count": cand.accepted_tick_count,
                    "dropped_future_count": cand.dropped_future_count,
                    "dropped_stale_count": cand.dropped_stale_count,
                    "disposition_detail": cand.detail,
                },
            }
            for cand in report.candidates
        ]
        raw = self._db.book_candidate_batch(header, candidate_rows)
        return BatchDeliveryReceipt(
            batch_id=report.batch_id,
            persisted=bool(raw["persisted"]),
            idempotent_replay=bool(raw["idempotent_replay"]),
            write_attempt=int(write_attempt),
            booked_stove_ids=tuple(raw["booked_stove_ids"]),
            new_stove_ids=tuple(raw["new_stove_ids"]),
            duplicate_stove_ids=tuple(raw["duplicate_stove_ids"]),
            degraded_db=self._db.degraded_db,
            recorded_at_utc=str(raw["recorded_at_utc"]),
        )

    def fetch_delivered_batch(self, batch_id: str) -> dict[str, Any] | None:
        """Return a previously delivered batch (header plus booked stoves) if present."""
        return self._db.fetch_swap_candidate_batch(batch_id)

    @staticmethod
    def all_reason_codes() -> tuple[str, ...]:
        return BATCH_REASON_CODES
