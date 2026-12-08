"""Multi-stove swap candidate batch contracts: eligibility, in-flight disposition, and idempotent delivery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


# ---------------------------------------------------------------------------
# Disposition / reason codes
# ---------------------------------------------------------------------------

class CandidateDisposition:
    """Final per-stove disposition decided by the batch coordinator."""

    COMPARABLE = "COMPARABLE"
    """Computed under the pinned contract and still eligible at delivery."""

    COMPARABLE_PARTIAL = "COMPARABLE_PARTIAL"
    """Survived a mid-flight contract change via re-screen (not fully recomputed)."""

    EXCLUDED_OOD = "EXCLUDED_OOD"
    """Rejected by the Helmholtz free-energy / z-norm OOD guard."""

    EXCLUDED_LOW_CONFIDENCE = "EXCLUDED_LOW_CONFIDENCE"
    """Effective fallback confidence below the policy floor."""

    EXCLUDED_EMPTY_WINDOW = "EXCLUDED_EMPTY_WINDOW"
    """No causal tick survived the strict cutoff window."""

    EXCLUDED_IN_FLIGHT_RULE = "EXCLUDED_IN_FLIGHT_RULE"
    """Lost qualification under the new contract observed while the batch was in flight."""

    PENDING_RECOMPUTE = "PENDING_RECOMPUTE"
    """Not evaluated before the contract changed; must be recomputed on the new contract."""


# New reason codes introduced by this module (existing engine codes are reused where noted).
BATCH_REASON_CODES: tuple[str, ...] = (
    "BATCH_CONTRACT_SKEW_DETECTED",
    "CANDIDATE_IN_FLIGHT_DISQUALIFIED",
    "CANDIDATE_RESCREENED_PARTIAL",
    "CANDIDATE_PENDING_RECOMPUTE",
    "CANDIDATE_BATCH_IDEMPOTENT_REPLAY",
    "CANDIDATE_BATCH_STOVE_DEDUPED",
)

# Dispositions the recommendation service is allowed to compare directly.
COMPARABLE_DISPOSITIONS: frozenset[str] = frozenset(
    {CandidateDisposition.COMPARABLE, CandidateDisposition.COMPARABLE_PARTIAL}
)


class EligibilityPolicyError(ValueError):
    """Raised when an eligibility policy configuration is internally invalid."""


@dataclass(frozen=True)
class EligibilityPolicy:
    """Deterministic qualification rules applied to every candidate in a batch."""

    min_effective_confidence: float = 0.55
    reject_ood: bool = True
    require_causal_ticks: bool = True

    def validate(self) -> None:
        if not (0.0 <= self.min_effective_confidence <= 1.0):
            raise EligibilityPolicyError(
                f"min_effective_confidence must lie within [0, 1], got {self.min_effective_confidence}"
            )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "EligibilityPolicy":
        if raw is None:
            return cls()
        return cls(
            min_effective_confidence=float(raw.get("min_effective_confidence", 0.55)),
            reject_ood=bool(raw.get("reject_ood", True)),
            require_causal_ticks=bool(raw.get("require_causal_ticks", True)),
        )


@dataclass(frozen=True)
class StoveCandidateRequest:
    """One stove's telemetry slice for a shared decision point."""

    stove_id: str
    ticks: tuple[Mapping[str, Any], ...]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "StoveCandidateRequest":
        stove_id = str(raw.get("stove_id") or "").strip()
        if not stove_id:
            raise ValueError("Each stove candidate requires a non-empty 'stove_id'")
        ticks = raw.get("ticks")
        if not isinstance(ticks, list):
            raise ValueError(f"Candidate {stove_id!r} requires a 'ticks' list")
        return cls(stove_id=stove_id, ticks=tuple(ticks))


@dataclass(frozen=True)
class EligibilityVerdict:
    """Result of applying an eligibility policy to one computed candidate frame."""

    eligible: bool
    disposition: str
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class StoveCandidate:
    """One fully computed and adjudicated stove candidate inside a decision batch."""

    stove_id: str
    furnace_id: str
    decision_ts_utc: str
    contract_version: int
    config_hash: str
    eligible: bool
    disposition: str
    reason_codes: tuple[str, ...]
    effective_confidence: float
    calibrated_swap_prob: float
    ood_rejected: bool
    accepted_tick_count: int
    dropped_future_count: int
    dropped_stale_count: int
    feature_digest: str
    feature_frame: dict[str, Any] = field(default_factory=dict)
    # Provenance of the contract under which this candidate was actually computed.
    computed_under_config_hash: str = ""
    computed_under_version: int = 0
    # For PENDING_RECOMPUTE / in-flight exclusion bookkeeping.
    detail: str = ""

    @property
    def comparable(self) -> bool:
        return self.disposition in COMPARABLE_DISPOSITIONS


@dataclass(frozen=True)
class ContractSkewEvent:
    """Record of a contract upgrade/rollback observed while a batch was in flight."""

    pinned_version: int
    pinned_config_hash: str
    active_version: int
    active_config_hash: str
    detected_after_stove: str
    action: str


@dataclass(frozen=True)
class CandidateBatchReport:
    """Full delivery envelope for one decision point's multi-stove candidate batch."""

    batch_id: str
    furnace_id: str
    decision_ts_utc: str
    horizon_seconds: int
    pinned_contract_version: int
    pinned_config_hash: str
    active_contract_version_at_delivery: int
    active_config_hash_at_delivery: str
    contract_changed_in_flight: bool
    skew_events: tuple[ContractSkewEvent, ...]
    candidates: tuple[StoveCandidate, ...]
    comparable_stove_ids: tuple[str, ...]
    excluded_stove_ids: tuple[str, ...]
    pending_stove_ids: tuple[str, ...]
    disposition_summary: dict[str, int]
    reason_codes: tuple[str, ...]
    persisted: bool = False
    idempotent_replay: bool = False
    write_attempt: int = 1
    newly_booked_stove_ids: tuple[str, ...] = ()
    already_booked_stove_ids: tuple[str, ...] = ()
    degraded_db: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "furnace_id": self.furnace_id,
            "decision_ts_utc": self.decision_ts_utc,
            "horizon_seconds": self.horizon_seconds,
            "pinned_contract_version": self.pinned_contract_version,
            "pinned_config_hash": self.pinned_config_hash,
            "active_contract_version_at_delivery": self.active_contract_version_at_delivery,
            "active_config_hash_at_delivery": self.active_config_hash_at_delivery,
            "contract_changed_in_flight": self.contract_changed_in_flight,
            "skew_events": [dict(event.__dict__) for event in self.skew_events],
            "candidates": [dict(candidate.__dict__) for candidate in self.candidates],
            "comparable_stove_ids": list(self.comparable_stove_ids),
            "excluded_stove_ids": list(self.excluded_stove_ids),
            "pending_stove_ids": list(self.pending_stove_ids),
            "disposition_summary": dict(self.disposition_summary),
            "reason_codes": list(self.reason_codes),
            "persisted": self.persisted,
            "idempotent_replay": self.idempotent_replay,
            "write_attempt": self.write_attempt,
            "newly_booked_stove_ids": list(self.newly_booked_stove_ids),
            "already_booked_stove_ids": list(self.already_booked_stove_ids),
            "degraded_db": self.degraded_db,
        }


@dataclass(frozen=True)
class BatchDeliveryReceipt:
    """Result of the idempotent persistent delivery of a candidate batch."""

    batch_id: str
    persisted: bool
    idempotent_replay: bool
    write_attempt: int
    booked_stove_ids: tuple[str, ...]
    new_stove_ids: tuple[str, ...]
    duplicate_stove_ids: tuple[str, ...]
    degraded_db: bool
    recorded_at_utc: str
