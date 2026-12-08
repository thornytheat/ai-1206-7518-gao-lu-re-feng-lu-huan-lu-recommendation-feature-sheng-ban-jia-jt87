"""SQLite WAL storage engine with BEGIN IMMEDIATE optimistic locking and unwritable-path fallback."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Mapping


class OptimisticVersionConflictError(ValueError):
    """Raised when a contract mutation specifies an outdated expected_version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"STALE_CONTRACT_VERSION: expected={expected_version}, actual={actual_version}"
        )


def canonical_config_hash(payload: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 digest of stove contract configuration fields."""
    material = {
        "schema_version": str(payload.get("schema_version") or "v3"),
        "binning_edges": payload.get("binning_edges") or {},
        "ood_energy_threshold": float(payload.get("ood_energy_threshold", -0.45)),
        "ood_z_norm_limit": float(payload.get("ood_z_norm_limit", 6.5)),
        "calibration_temperature": float(payload.get("calibration_temperature", 1.35)),
        "proxy_coupling": payload.get("proxy_coupling") or {},
        "derived_dag": payload.get("derived_dag") or [],
    }
    encoded = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class StoveWalDatabase:
    """Thread-safe SQLite WAL database for stove contracts and provenance hash chains."""

    def __init__(self, db_path: str | Path) -> None:
        self.requested_path = str(db_path)
        self.degraded_db = False
        self.fallback_reason: str | None = None
        self.actual_path = self.requested_path
        self._conn = self._open_with_fallback(Path(db_path))
        self._init_schema()

    def _open_with_fallback(self, target: Path) -> sqlite3.Connection:
        if str(target) == ":memory:":
            conn = sqlite3.connect(":memory:", timeout=5.0, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), timeout=5.0, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            return conn
        except (OSError, sqlite3.Error) as exc:
            self.degraded_db = True
            self.fallback_reason = f"UNWRITABLE_DB_PATH: {type(exc).__name__}"
            fallback_dir = Path(tempfile.mkdtemp(prefix="blast_stove_wal_fallback_"))
            fallback_file = fallback_dir / "fallback.sqlite3"
            self.actual_path = str(fallback_file)
            conn = sqlite3.connect(str(fallback_file), timeout=5.0, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            return conn

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS contract_versions (
                version INTEGER PRIMARY KEY,
                schema_version TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                config_hash TEXT NOT NULL,
                updated_by TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS contract_pointer (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                active_version INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS contract_audit_events (
                event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL,
                from_version INTEGER NOT NULL,
                to_version INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                actor TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS provenance_chain (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL,
                stove_id TEXT NOT NULL,
                decision_ts_utc TEXT NOT NULL,
                config_hash TEXT NOT NULL,
                feature_digest TEXT NOT NULL,
                tiers_json TEXT NOT NULL,
                ood_rejected INTEGER NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS swap_candidate_batches (
                batch_id TEXT PRIMARY KEY,
                furnace_id TEXT NOT NULL,
                decision_ts_utc TEXT NOT NULL,
                horizon_seconds INTEGER NOT NULL,
                pinned_contract_version INTEGER NOT NULL,
                pinned_config_hash TEXT NOT NULL,
                active_contract_version_at_delivery INTEGER NOT NULL,
                active_config_hash_at_delivery TEXT NOT NULL,
                contract_changed_in_flight INTEGER NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS swap_candidate_bookings (
                booking_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                stove_id TEXT NOT NULL,
                eligible INTEGER NOT NULL,
                disposition TEXT NOT NULL,
                contract_version INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                feature_digest TEXT NOT NULL,
                reason_codes_json TEXT NOT NULL,
                frame_json TEXT NOT NULL,
                booked_at_utc TEXT NOT NULL,
                UNIQUE(batch_id, stove_id)
            );
            """
        )

    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    def ensure_seeded_contract(self, seed_payload: Mapping[str, Any]) -> dict[str, Any]:
        """Insert initial version 1 contract if pointer table is empty."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ptr = self._conn.execute(
                "SELECT active_version, config_hash, updated_at_utc FROM contract_pointer WHERE singleton_id = 1"
            ).fetchone()
            if ptr is not None:
                row = self._conn.execute(
                    "SELECT * FROM contract_versions WHERE version = ?",
                    (int(ptr["active_version"]),),
                ).fetchone()
                self._conn.execute("COMMIT;")
                return self._row_to_contract_dict(row)

            version = int(seed_payload.get("version", 1))
            cfg_hash = canonical_config_hash(seed_payload)
            now_iso = utc_now_iso()
            payload_json = json.dumps(dict(seed_payload), sort_keys=True, ensure_ascii=False)
            self._conn.execute(
                """
                INSERT INTO contract_versions(version, schema_version, payload_json, config_hash, updated_by, note, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version,
                    str(seed_payload.get("schema_version") or "v3"),
                    payload_json,
                    cfg_hash,
                    str(seed_payload.get("updated_by") or "seed_bootstrap"),
                    str(seed_payload.get("note") or "Initial seed contract"),
                    now_iso,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO contract_pointer(singleton_id, active_version, config_hash, updated_at_utc)
                VALUES (1, ?, ?, ?)
                """,
                (version, cfg_hash, now_iso),
            )
            self._conn.execute(
                """
                INSERT INTO contract_audit_events(action, from_version, to_version, config_hash, actor, note, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("seed", 0, version, cfg_hash, "seed_bootstrap", "Initial seed contract", now_iso),
            )
            row = self._conn.execute(
                "SELECT * FROM contract_versions WHERE version = ?",
                (version,),
            ).fetchone()
            self._conn.execute("COMMIT;")
            return self._row_to_contract_dict(row)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_active_contract(self) -> dict[str, Any] | None:
        ptr = self._conn.execute(
            "SELECT active_version FROM contract_pointer WHERE singleton_id = 1"
        ).fetchone()
        if ptr is None:
            return None
        row = self._conn.execute(
            "SELECT * FROM contract_versions WHERE version = ?",
            (int(ptr["active_version"]),),
        ).fetchone()
        return self._row_to_contract_dict(row) if row is not None else None

    def list_contract_history(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM contract_versions ORDER BY version ASC"
        ).fetchall()
        return [self._row_to_contract_dict(row) for row in rows]

    def apply_optimistic_upgrade(
        self,
        expected_version: int,
        patch: Mapping[str, Any],
        updated_by: str = "furnace_engineer",
        note: str = "Contract upgrade",
    ) -> tuple[int, dict[str, Any]]:
        """Atomically advance contract version inside BEGIN IMMEDIATE after checking expected_version."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ptr = self._conn.execute(
                "SELECT active_version FROM contract_pointer WHERE singleton_id = 1"
            ).fetchone()
            if ptr is None:
                raise RuntimeError("Contract pointer is not initialized")
            current_ver = int(ptr["active_version"])
            if int(expected_version) != current_ver:
                raise OptimisticVersionConflictError(int(expected_version), current_ver)

            cur_row = self._conn.execute(
                "SELECT payload_json FROM contract_versions WHERE version = ?",
                (current_ver,),
            ).fetchone()
            merged = json.loads(cur_row["payload_json"])
            for key, val in patch.items():
                if key == "version":
                    continue
                merged[key] = val

            max_row = self._conn.execute("SELECT MAX(version) AS max_v FROM contract_versions").fetchone()
            next_ver = int(max_row["max_v"]) + 1
            merged["version"] = next_ver
            merged["updated_by"] = updated_by
            merged["note"] = note
            cfg_hash = canonical_config_hash(merged)
            now_iso = utc_now_iso()

            self._conn.execute(
                """
                INSERT INTO contract_versions(version, schema_version, payload_json, config_hash, updated_by, note, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_ver,
                    str(merged.get("schema_version") or "v3"),
                    json.dumps(merged, sort_keys=True, ensure_ascii=False),
                    cfg_hash,
                    updated_by,
                    note,
                    now_iso,
                ),
            )
            self._conn.execute(
                """
                UPDATE contract_pointer
                SET active_version = ?, config_hash = ?, updated_at_utc = ?
                WHERE singleton_id = 1
                """,
                (next_ver, cfg_hash, now_iso),
            )
            self._conn.execute(
                """
                INSERT INTO contract_audit_events(action, from_version, to_version, config_hash, actor, note, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("upgrade", current_ver, next_ver, cfg_hash, updated_by, note, now_iso),
            )
            new_row = self._conn.execute(
                "SELECT * FROM contract_versions WHERE version = ?",
                (next_ver,),
            ).fetchone()
            self._conn.execute("COMMIT;")
            return current_ver, self._row_to_contract_dict(new_row)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def apply_optimistic_rollback(
        self,
        expected_version: int,
        target_version: int,
        updated_by: str = "furnace_engineer",
        note: str = "Contract rollback",
    ) -> tuple[int, dict[str, Any]]:
        """Atomically roll back to target_version by recording a new monotonic version under optimistic lock."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ptr = self._conn.execute(
                "SELECT active_version FROM contract_pointer WHERE singleton_id = 1"
            ).fetchone()
            if ptr is None:
                raise RuntimeError("Contract pointer is not initialized")
            current_ver = int(ptr["active_version"])
            if int(expected_version) != current_ver:
                raise OptimisticVersionConflictError(int(expected_version), current_ver)

            target_row = self._conn.execute(
                "SELECT * FROM contract_versions WHERE version = ?",
                (int(target_version),),
            ).fetchone()
            if target_row is None:
                raise ValueError(f"Target rollback version {target_version} does not exist")

            restored = json.loads(target_row["payload_json"])
            max_row = self._conn.execute("SELECT MAX(version) AS max_v FROM contract_versions").fetchone()
            next_ver = int(max_row["max_v"]) + 1
            restored["version"] = next_ver
            restored["updated_by"] = updated_by
            restored["note"] = f"{note} (restored from v{target_version})"
            cfg_hash = canonical_config_hash(restored)
            now_iso = utc_now_iso()

            self._conn.execute(
                """
                INSERT INTO contract_versions(version, schema_version, payload_json, config_hash, updated_by, note, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_ver,
                    str(restored.get("schema_version") or "v3"),
                    json.dumps(restored, sort_keys=True, ensure_ascii=False),
                    cfg_hash,
                    updated_by,
                    restored["note"],
                    now_iso,
                ),
            )
            self._conn.execute(
                """
                UPDATE contract_pointer
                SET active_version = ?, config_hash = ?, updated_at_utc = ?
                WHERE singleton_id = 1
                """,
                (next_ver, cfg_hash, now_iso),
            )
            self._conn.execute(
                """
                INSERT INTO contract_audit_events(action, from_version, to_version, config_hash, actor, note, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("rollback", current_ver, next_ver, cfg_hash, updated_by, restored["note"], now_iso),
            )
            new_row = self._conn.execute(
                "SELECT * FROM contract_versions WHERE version = ?",
                (next_ver,),
            ).fetchone()
            self._conn.execute("COMMIT;")
            return current_ver, self._row_to_contract_dict(new_row)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def append_provenance_row(
        self,
        event_id: str,
        stove_id: str,
        decision_ts_utc: str,
        config_hash: str,
        feature_digest: str,
        tiers_summary: Mapping[str, str],
        ood_rejected: bool,
    ) -> dict[str, Any]:
        """Append one SHA-256 hash-chained provenance row atomically."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            last = self._conn.execute(
                "SELECT entry_hash FROM provenance_chain ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(last["entry_hash"]) if last is not None else ("0" * 64)
            tiers_json = json.dumps(dict(tiers_summary), sort_keys=True, ensure_ascii=False)
            recorded_at = utc_now_iso()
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
            entry_hash = hashlib.sha256(material.encode("utf-8")).hexdigest()
            cur = self._conn.execute(
                """
                INSERT INTO provenance_chain(
                    event_id, stove_id, decision_ts_utc, config_hash, feature_digest,
                    tiers_json, ood_rejected, prev_hash, entry_hash, recorded_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    stove_id,
                    decision_ts_utc,
                    config_hash,
                    feature_digest,
                    tiers_json,
                    1 if ood_rejected else 0,
                    prev_hash,
                    entry_hash,
                    recorded_at,
                ),
            )
            seq = int(cur.lastrowid)
            self._conn.execute("COMMIT;")
            return {
                "seq": seq,
                "event_id": event_id,
                "stove_id": stove_id,
                "decision_ts_utc": decision_ts_utc,
                "config_hash": config_hash,
                "feature_digest": feature_digest,
                "tiers_summary": dict(tiers_summary),
                "ood_rejected": bool(ood_rejected),
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
                "recorded_at_utc": recorded_at,
            }
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def fetch_provenance_rows(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM provenance_chain ORDER BY seq ASC").fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            out.append(
                {
                    "seq": int(row["seq"]),
                    "event_id": str(row["event_id"]),
                    "stove_id": str(row["stove_id"]),
                    "decision_ts_utc": str(row["decision_ts_utc"]),
                    "config_hash": str(row["config_hash"]),
                    "feature_digest": str(row["feature_digest"]),
                    "tiers_summary": json.loads(row["tiers_json"]),
                    "ood_rejected": bool(row["ood_rejected"]),
                    "prev_hash": str(row["prev_hash"]),
                    "entry_hash": str(row["entry_hash"]),
                    "recorded_at_utc": str(row["recorded_at_utc"]),
                }
            )
        return out

    def fetch_swap_candidate_batch(self, batch_id: str) -> dict[str, Any] | None:
        """Fetch a previously delivered candidate batch header and all booked stoves."""
        header = self._conn.execute(
            "SELECT * FROM swap_candidate_batches WHERE batch_id = ?",
            (str(batch_id),),
        ).fetchone()
        if header is None:
            return None
        rows = self._conn.execute(
            "SELECT * FROM swap_candidate_bookings WHERE batch_id = ? ORDER BY booking_seq ASC",
            (str(batch_id),),
        ).fetchall()
        bookings = [
            {
                "booking_seq": int(row["booking_seq"]),
                "batch_id": str(row["batch_id"]),
                "stove_id": str(row["stove_id"]),
                "eligible": bool(row["eligible"]),
                "disposition": str(row["disposition"]),
                "contract_version": int(row["contract_version"]),
                "config_hash": str(row["config_hash"]),
                "feature_digest": str(row["feature_digest"]),
                "reason_codes": json.loads(row["reason_codes_json"]),
                "frame": json.loads(row["frame_json"]),
                "booked_at_utc": str(row["booked_at_utc"]),
            }
            for row in rows
        ]
        return {
            "batch_id": str(header["batch_id"]),
            "furnace_id": str(header["furnace_id"]),
            "decision_ts_utc": str(header["decision_ts_utc"]),
            "horizon_seconds": int(header["horizon_seconds"]),
            "pinned_contract_version": int(header["pinned_contract_version"]),
            "pinned_config_hash": str(header["pinned_config_hash"]),
            "active_contract_version_at_delivery": int(header["active_contract_version_at_delivery"]),
            "active_config_hash_at_delivery": str(header["active_config_hash_at_delivery"]),
            "contract_changed_in_flight": bool(header["contract_changed_in_flight"]),
            "created_at_utc": str(header["created_at_utc"]),
            "bookings": bookings,
        }

    def list_booked_stove_ids(self, batch_id: str) -> list[str]:
        """Return the stove ids already booked under a batch id, in booking order."""
        rows = self._conn.execute(
            "SELECT stove_id FROM swap_candidate_bookings WHERE batch_id = ? ORDER BY booking_seq ASC",
            (str(batch_id),),
        ).fetchall()
        return [str(row["stove_id"]) for row in rows]

    def book_candidate_batch(
        self,
        batch_header: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Idempotently book a candidate batch header and its per-stove rows in one transaction.

        Retries with the same ``batch_id`` never duplicate an already booked stove:
        the unique (batch_id, stove_id) constraint plus INSERT OR IGNORE guarantees
        at-most-once booking even when a previous attempt was interrupted mid-write.
        """
        batch_id = str(batch_header["batch_id"])
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            now_iso = utc_now_iso()
            existing_header = self._conn.execute(
                "SELECT batch_id FROM swap_candidate_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            idempotent_replay = existing_header is not None
            if existing_header is None:
                self._conn.execute(
                    """
                    INSERT INTO swap_candidate_batches(
                        batch_id, furnace_id, decision_ts_utc, horizon_seconds,
                        pinned_contract_version, pinned_config_hash,
                        active_contract_version_at_delivery, active_config_hash_at_delivery,
                        contract_changed_in_flight, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        batch_id,
                        str(batch_header["furnace_id"]),
                        str(batch_header["decision_ts_utc"]),
                        int(batch_header["horizon_seconds"]),
                        int(batch_header["pinned_contract_version"]),
                        str(batch_header["pinned_config_hash"]),
                        int(batch_header["active_contract_version_at_delivery"]),
                        str(batch_header["active_config_hash_at_delivery"]),
                        1 if batch_header.get("contract_changed_in_flight") else 0,
                        now_iso,
                    ),
                )

            already_booked = {
                str(row["stove_id"])
                for row in self._conn.execute(
                    "SELECT stove_id FROM swap_candidate_bookings WHERE batch_id = ?",
                    (batch_id,),
                ).fetchall()
            }
            new_stove_ids: list[str] = []
            duplicate_stove_ids: list[str] = []
            for cand in candidates:
                stove_id = str(cand["stove_id"])
                if stove_id in already_booked:
                    duplicate_stove_ids.append(stove_id)
                    continue
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO swap_candidate_bookings(
                        batch_id, stove_id, eligible, disposition, contract_version,
                        config_hash, feature_digest, reason_codes_json, frame_json, booked_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        batch_id,
                        stove_id,
                        1 if cand.get("eligible") else 0,
                        str(cand["disposition"]),
                        int(cand["contract_version"]),
                        str(cand["config_hash"]),
                        str(cand["feature_digest"]),
                        json.dumps(list(cand.get("reason_codes") or []), sort_keys=True, ensure_ascii=False),
                        json.dumps(dict(cand.get("feature_frame") or {}), sort_keys=True, ensure_ascii=False),
                        now_iso,
                    ),
                )
                if cur.rowcount > 0:
                    new_stove_ids.append(stove_id)
                    already_booked.add(stove_id)
                else:
                    duplicate_stove_ids.append(stove_id)

            booked_rows = self._conn.execute(
                "SELECT stove_id FROM swap_candidate_bookings WHERE batch_id = ? ORDER BY booking_seq ASC",
                (batch_id,),
            ).fetchall()
            self._conn.execute("COMMIT;")
            return {
                "batch_id": batch_id,
                "persisted": True,
                "idempotent_replay": idempotent_replay or bool(duplicate_stove_ids),
                "booked_stove_ids": [str(row["stove_id"]) for row in booked_rows],
                "new_stove_ids": new_stove_ids,
                "duplicate_stove_ids": duplicate_stove_ids,
                "recorded_at_utc": now_iso,
            }
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def _row_to_contract_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        payload = json.loads(row["payload_json"])
        payload["version"] = int(row["version"])
        payload["schema_version"] = str(row["schema_version"])
        payload["config_hash"] = str(row["config_hash"])
        payload["updated_by"] = str(row["updated_by"])
        payload["note"] = str(row["note"])
        payload["updated_at_utc"] = str(row["created_at_utc"])
        payload["degraded_db"] = self.degraded_db
        return payload
