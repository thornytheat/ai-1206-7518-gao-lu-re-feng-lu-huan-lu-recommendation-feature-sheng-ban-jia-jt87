"""SHA-256 hash-chained feature provenance audit, config cache, and atomic JSON export."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from ..stove_wal_db import StoveWalDatabase
from .contracts import (
    GENESIS_PROVENANCE_HASH,
    AtomicExportReceipt,
    ChainVerificationReport,
    ProvenanceEntry,
)


def compute_provenance_entry_hash(
    event_id: str,
    stove_id: str,
    decision_ts_utc: str,
    config_hash: str,
    feature_digest: str,
    tiers_summary: Mapping[str, str],
    ood_rejected: bool,
    prev_hash: str,
) -> str:
    """Compute canonical SHA-256 digest matching SQLite WAL storage format."""
    tiers_json = json.dumps(dict(tiers_summary), sort_keys=True, ensure_ascii=False)
    material = json.dumps(
        {
            "event_id": event_id,
            "stove_id": stove_id,
            "decision_ts_utc": decision_ts_utc,
            "config_hash": config_hash,
            "feature_digest": feature_digest,
            "tiers_json": tiers_json,
            "ood_rejected": bool(ood_rejected),
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _row_to_entry(row: Mapping[str, Any]) -> ProvenanceEntry:
    return ProvenanceEntry(
        seq=int(row["seq"]),
        event_id=str(row["event_id"]),
        stove_id=str(row["stove_id"]),
        decision_ts_utc=str(row["decision_ts_utc"]),
        config_hash=str(row["config_hash"]),
        feature_digest=str(row["feature_digest"]),
        tiers_summary={str(k): str(v) for k, v in dict(row["tiers_summary"]).items()},
        ood_rejected=bool(row["ood_rejected"]),
        prev_hash=str(row["prev_hash"]),
        entry_hash=str(row["entry_hash"]),
        recorded_at_utc=str(row["recorded_at_utc"]),
    )


class HotblastFeatAudit:
    """Manages hash-chained feature provenance logs, config-hash summary cache, and atomic exports."""

    def __init__(self, db: StoveWalDatabase | None = None) -> None:
        self._db = db
        self._memory_entries: list[dict[str, Any]] = []
        self._summary_cache: dict[str, dict[str, Any]] = {}
        self._active_config_hash: str | None = None
        self._hits: int = 0
        self._misses: int = 0
        self._invalidations: int = 0

    def bind_db(self, db: StoveWalDatabase) -> None:
        self._db = db
        self._summary_cache.clear()

    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        cleared = len(self._summary_cache)
        self._summary_cache.clear()
        if new_config_hash is not None:
            self._active_config_hash = new_config_hash
        self._invalidations += 1
        return cleared

    def cache_stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._summary_cache),
            "hits": self._hits,
            "misses": self._misses,
            "invalidations": self._invalidations,
            "active_config_hash": self._active_config_hash,
        }

    def record_provenance(
        self,
        event_id: str,
        stove_id: str,
        decision_ts_utc: str,
        config_hash: str,
        feature_digest: str,
        tiers_summary: Mapping[str, str],
        ood_rejected: bool,
    ) -> ProvenanceEntry:
        """Append a new hash-chained provenance entry and invalidate cached summary."""
        if self._db is not None:
            row = self._db.append_provenance_row(
                event_id=event_id,
                stove_id=stove_id,
                decision_ts_utc=decision_ts_utc,
                config_hash=config_hash,
                feature_digest=feature_digest,
                tiers_summary=tiers_summary,
                ood_rejected=ood_rejected,
            )
            self._summary_cache.clear()
            return _row_to_entry(row)

        prev_hash = self._memory_entries[-1]["entry_hash"] if self._memory_entries else GENESIS_PROVENANCE_HASH
        entry_hash = compute_provenance_entry_hash(
            event_id=event_id,
            stove_id=stove_id,
            decision_ts_utc=decision_ts_utc,
            config_hash=config_hash,
            feature_digest=feature_digest,
            tiers_summary=tiers_summary,
            ood_rejected=ood_rejected,
            prev_hash=prev_hash,
        )
        seq = len(self._memory_entries) + 1
        row = {
            "seq": seq,
            "event_id": event_id,
            "stove_id": stove_id,
            "decision_ts_utc": decision_ts_utc,
            "config_hash": config_hash,
            "feature_digest": feature_digest,
            "tiers_summary": {str(k): str(v) for k, v in tiers_summary.items()},
            "ood_rejected": bool(ood_rejected),
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
            "recorded_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        self._memory_entries.append(row)
        self._summary_cache.clear()
        return _row_to_entry(row)

    def list_entries(self) -> list[ProvenanceEntry]:
        raw_rows = self._db.fetch_provenance_rows() if self._db is not None else list(self._memory_entries)
        return [_row_to_entry(row) for row in raw_rows]

    def verify_chain(self, entries: Sequence[ProvenanceEntry | Mapping[str, Any]] | None = None) -> ChainVerificationReport:
        """Verify linkage prev_hash[k] == entry_hash[k-1] and recompute every SHA-256 entry_hash."""
        items = (
            [_row_to_entry(e) if isinstance(e, Mapping) else e for e in entries]
            if entries is not None
            else self.list_entries()
        )
        if not items:
            return ChainVerificationReport(
                valid=True,
                total_entries=0,
                broken_seq=None,
                reason="EMPTY_CHAIN",
                head_hash=GENESIS_PROVENANCE_HASH,
            )

        expected_prev = GENESIS_PROVENANCE_HASH
        for item in items:
            if item.prev_hash != expected_prev:
                return ChainVerificationReport(
                    valid=False,
                    total_entries=len(items),
                    broken_seq=item.seq,
                    reason=f"PREV_HASH_MISMATCH at seq={item.seq}",
                    head_hash=items[-1].entry_hash,
                )
            recomputed = compute_provenance_entry_hash(
                event_id=item.event_id,
                stove_id=item.stove_id,
                decision_ts_utc=item.decision_ts_utc,
                config_hash=item.config_hash,
                feature_digest=item.feature_digest,
                tiers_summary=item.tiers_summary,
                ood_rejected=item.ood_rejected,
                prev_hash=item.prev_hash,
            )
            if recomputed != item.entry_hash:
                return ChainVerificationReport(
                    valid=False,
                    total_entries=len(items),
                    broken_seq=item.seq,
                    reason=f"ENTRY_HASH_TAMPERED at seq={item.seq}",
                    head_hash=items[-1].entry_hash,
                )
            expected_prev = item.entry_hash

        return ChainVerificationReport(
            valid=True,
            total_entries=len(items),
            broken_seq=None,
            reason="VERIFIED",
            head_hash=items[-1].entry_hash,
        )

    def summarize_provenance(self, config_hash: str) -> dict[str, Any]:
        """Return cached provenance digest summary keyed by active config_hash."""
        if self._active_config_hash is not None and self._active_config_hash != config_hash:
            self.invalidate_cache(config_hash)
        elif self._active_config_hash is None:
            self._active_config_hash = config_hash

        cached = self._summary_cache.get(config_hash)
        if cached is not None:
            self._hits += 1
            return {**cached, "cache_hit": True}

        self._misses += 1
        entries = self.list_entries()
        report = self.verify_chain(entries)
        matching = sum(1 for e in entries if e.config_hash == config_hash)
        ood_count = sum(1 for e in entries if e.ood_rejected)
        summary = {
            "config_hash": config_hash,
            "total_entries": report.total_entries,
            "matching_config_entries": matching,
            "ood_rejected_count": ood_count,
            "chain_valid": report.valid,
            "head_hash": report.head_hash,
            "cache_hit": False,
        }
        self._summary_cache[config_hash] = summary
        return dict(summary)

    def export_atomic_json(self, output_path: str | Path, config_hash: str) -> AtomicExportReceipt:
        """Atomically export audit ledger using sibling temp file, fsync, and os.replace."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        entries = self.list_entries()
        report = self.verify_chain(entries)
        payload = {
            "service": "blast_stove_feats",
            "config_hash": config_hash,
            "chain_valid": report.valid,
            "head_hash": report.head_hash,
            "total_entries": report.total_entries,
            "entries": [item.to_dict() for item in entries],
        }
        encoded = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")

        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(target.parent),
                prefix=f".{target.stem}_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_name = tmp_file.name
                tmp_file.write(encoded)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_name, str(target))
            tmp_name = None
        finally:
            if tmp_name is not None and os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

        file_sha = hashlib.sha256(encoded).hexdigest()
        return AtomicExportReceipt(
            export_path=str(target),
            entries_exported=len(entries),
            chain_valid=report.valid,
            head_hash=report.head_hash,
            file_sha256=file_sha,
            bytes_written=len(encoded),
            config_hash=config_hash,
            details={"atomic_method": "NamedTemporaryFile+fsync+os.replace"},
        )


_DEFAULT_AUDITOR = HotblastFeatAudit()


def get_default_auditor() -> HotblastFeatAudit:
    """Return process-wide audit ledger instance for cache invalidation hooks."""
    return _DEFAULT_AUDITOR


def invalidate_audit_cache(new_config_hash: str | None = None) -> int:
    """Public cache invalidation hook invoked on contract upgrade or rollback."""
    return _DEFAULT_AUDITOR.invalidate_cache(new_config_hash=new_config_hash)
