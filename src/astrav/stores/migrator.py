"""Checksummed SQL migrator with mandatory ``trial_ledger`` append-only trigger verification."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REQUIRED_TRIAL_LEDGER_TRIGGERS: frozenset[str] = frozenset(
    {"trg_trial_ledger_no_update", "trg_trial_ledger_no_delete"}
)


class MigrationError(RuntimeError):
    """Raised on migration checksum mismatch or missing append-only DB triggers."""


def _migrations_dir(dialect: str) -> Path:
    return Path(__file__).resolve().parent / "migrations" / dialect


def list_migration_files(dialect: str) -> list[tuple[str, str, str]]:
    """Return sorted ``(version, sha256, sql_text)`` tuples for ``sqlite`` or ``postgres``."""
    base = _migrations_dir(dialect)
    if not base.is_dir():
        msg = f"Missing migrations directory for dialect {dialect!r}: {base}"
        raise MigrationError(msg)
    entries: list[tuple[str, str, str]] = []
    for path in sorted(base.glob("*.sql")):
        sql_text = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(sql_text.encode("utf-8")).hexdigest()
        entries.append((path.stem, digest, sql_text))
    return entries


def verify_sqlite_trial_ledger_triggers(conn: sqlite3.Connection) -> None:
    """Assert that ``trial_ledger`` BEFORE UPDATE and BEFORE DELETE triggers exist."""
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = 'trial_ledger'"
    ).fetchall()
    present = {str(row[0]) for row in rows}
    missing = REQUIRED_TRIAL_LEDGER_TRIGGERS - present
    if missing:
        msg = f"Missing mandatory append-only triggers on trial_ledger: {sorted(missing)}"
        raise MigrationError(msg)


def apply_sqlite_migrations(conn: sqlite3.Connection) -> list[str]:
    """Apply pending SQLite migrations, verify checksums, and assert append-only triggers."""
    conn.execute("PRAGMA recursive_triggers = ON")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            applied_utc TEXT NOT NULL
        )
        """
    )
    existing = {
        str(row[0]): str(row[1])
        for row in conn.execute("SELECT version, sha256 FROM schema_migrations").fetchall()
    }
    applied: list[str] = []
    for version, digest, sql_text in list_migration_files("sqlite"):
        if version in existing:
            if existing[version] != digest:
                msg = (
                    f"Migration checksum drift for {version}: "
                    f"recorded={existing[version]}, on_disk={digest}"
                )
                raise MigrationError(msg)
            continue
        conn.executescript(sql_text)
        conn.execute(
            "INSERT INTO schema_migrations (version, sha256, applied_utc) VALUES (?, ?, ?)",
            (version, digest, datetime.now(UTC).isoformat()),
        )
        conn.commit()
        applied.append(version)
    verify_sqlite_trial_ledger_triggers(conn)
    return applied


def verify_postgres_trial_ledger_triggers(conn: Any) -> None:
    """Assert that PostgreSQL ``trial_ledger`` append-only triggers exist in ``pg_trigger``."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT tgname
            FROM pg_trigger
            WHERE NOT tgisinternal
              AND tgrelid = 'trial_ledger'::regclass
            """
        )
        present = {str(row[0]) for row in cur.fetchall()}
    missing = REQUIRED_TRIAL_LEDGER_TRIGGERS - present
    if missing:
        msg = f"Missing mandatory PostgreSQL triggers on trial_ledger: {sorted(missing)}"
        raise MigrationError(msg)


def apply_postgres_migrations(conn: Any) -> list[str]:
    """Apply pending PostgreSQL migrations, verify checksums, and assert append-only triggers."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                applied_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
        cur.execute("SELECT version, sha256 FROM schema_migrations")
        existing = {str(row[0]): str(row[1]) for row in cur.fetchall()}
    applied: list[str] = []
    for version, digest, sql_text in list_migration_files("postgres"):
        if version in existing:
            if existing[version] != digest:
                msg = (
                    f"Migration checksum drift for {version}: "
                    f"recorded={existing[version]}, on_disk={digest}"
                )
                raise MigrationError(msg)
            continue
        with conn.cursor() as cur:
            cur.execute(sql_text)
            cur.execute(
                "INSERT INTO schema_migrations (version, sha256) VALUES (%s, %s)",
                (version, digest),
            )
        conn.commit()
        applied.append(version)
    verify_postgres_trial_ledger_triggers(conn)
    return applied
