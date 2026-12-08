"""Feature provenance audit hash-chain and atomic export contracts."""

from __future__ import annotations

from dataclasses import dataclass, field


GENESIS_PROVENANCE_HASH: str = "0" * 64


@dataclass(frozen=True)
class ProvenanceEntry:
    """Single immutable SHA-256 hash-chained feature generation record."""

    seq: int
    event_id: str
    stove_id: str
    decision_ts_utc: str
    config_hash: str
    feature_digest: str
    tiers_summary: dict[str, str]
    ood_rejected: bool
    prev_hash: str
    entry_hash: str
    recorded_at_utc: str

    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "event_id": self.event_id,
            "stove_id": self.stove_id,
            "decision_ts_utc": self.decision_ts_utc,
            "config_hash": self.config_hash,
            "feature_digest": self.feature_digest,
            "tiers_summary": dict(self.tiers_summary),
            "ood_rejected": self.ood_rejected,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "recorded_at_utc": self.recorded_at_utc,
        }


@dataclass(frozen=True)
class ChainVerificationReport:
    """Result of full SHA-256 provenance chain integrity audit."""

    valid: bool
    total_entries: int
    broken_seq: int | None
    reason: str
    head_hash: str


@dataclass(frozen=True)
class AtomicExportReceipt:
    """Metadata returned after atomic fsync + os.replace JSON audit export."""

    export_path: str
    entries_exported: int
    chain_valid: bool
    head_hash: str
    file_sha256: str
    bytes_written: int
    config_hash: str
    details: dict[str, object] = field(default_factory=dict)
