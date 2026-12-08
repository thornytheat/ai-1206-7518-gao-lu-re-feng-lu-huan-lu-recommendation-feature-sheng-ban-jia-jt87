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
