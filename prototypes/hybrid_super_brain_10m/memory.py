"""Lossless, auditable episodic key-value memory and bounded write gate."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Optional


class MemoryConflictError(ValueError):
    """An existing fact would be changed without explicit overwrite."""


class MemoryIntegrityError(RuntimeError):
    """A stored value no longer matches its SHA-256 digest."""


@dataclass(frozen=True)
class MemoryRecord:
    namespace: str
    key: str
    value: str
    source: str
    confidence: float
    created_at: str
    updated_at: str
    checksum_sha256: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class GateDecision:
    accepted: bool
    score: float
    reason: str


class RationalMemoryGate:
    """Scores caller-provided novelty/utility/confidence; it is not a truth detector."""
    def __init__(self, threshold: float = 0.62) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = threshold

    def decide(
        self, *, novelty: float, usefulness: float, confidence: float,
        explicit_request: bool = False, sensitive: bool = False,
    ) -> GateDecision:
        for name, value in (("novelty", novelty), ("usefulness", usefulness), ("confidence", confidence)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if sensitive:
            return GateDecision(False, 0.0, "blocked_sensitive_data")
        score = 0.45 * novelty + 0.35 * usefulness + 0.20 * confidence
        if explicit_request and confidence >= 0.5:
            return GateDecision(True, score, "explicit_user_request")
        if score >= self.threshold and confidence >= 0.55:
            return GateDecision(True, score, "information_value_threshold_met")
        return GateDecision(False, score, "insufficient_novelty_utility_or_confidence")


class ExactHippocampus:
    """SQLite exact UTF-8 record store with checksums and conflict protection.

    This preserves the text supplied by the caller. It cannot ensure that a
    natural-language extractor supplied a true or correctly resolved fact.
    """
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._connection = sqlite3.connect(self.path)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS facts (
                namespace TEXT NOT NULL, normalized_key TEXT NOT NULL,
                key_text TEXT NOT NULL, value_text TEXT NOT NULL,
                source TEXT NOT NULL, confidence REAL NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                checksum_sha256 TEXT NOT NULL, metadata_json TEXT NOT NULL,
                PRIMARY KEY(namespace, normalized_key)
            )"""
        )
        self._connection.commit()

    @staticmethod
    def _normalize_key(key: str) -> str:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key must be a non-empty string")
        return key.strip().casefold()

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _checksum(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def put(
        self, key: str, value: str, *, namespace: str = "default",
        source: str = "explicit_user_fact", confidence: float = 1.0,
        metadata: Optional[dict[str, Any]] = None, overwrite: bool = False,
    ) -> MemoryRecord:
        normalized_key = self._normalize_key(key)
        if not isinstance(value, str):
            raise TypeError("value must be a string to preserve exact UTF-8 content")
        if not namespace or not isinstance(namespace, str):
            raise ValueError("namespace must be a non-empty string")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        metadata = metadata or {}
        metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        now, checksum = self._timestamp(), self._checksum(value)
        existing = self._connection.execute(
            "SELECT * FROM facts WHERE namespace=? AND normalized_key=?",
            (namespace, normalized_key),
        ).fetchone()
        if existing is not None and existing["value_text"] != value and not overwrite:
            raise MemoryConflictError(
                "conflicting value already exists; pass overwrite=True only after review"
            )
        if existing is None:
            self._connection.execute(
                "INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (namespace, normalized_key, key, value, source, confidence,
                 now, now, checksum, metadata_json),
            )
        else:
            self._connection.execute(
                """UPDATE facts SET key_text=?, value_text=?, source=?, confidence=?,
                   updated_at=?, checksum_sha256=?, metadata_json=?
                   WHERE namespace=? AND normalized_key=?""",
                (key, value, source, confidence, now, checksum, metadata_json,
                 namespace, normalized_key),
            )
        self._connection.commit()
        record = self.get(key, namespace=namespace)
        assert record is not None
        return record

    def get(self, key: str, *, namespace: str = "default") -> Optional[MemoryRecord]:
        normalized_key = self._normalize_key(key)
        row = self._connection.execute(
            "SELECT * FROM facts WHERE namespace=? AND normalized_key=?",
            (namespace, normalized_key),
        ).fetchone()
        if row is None:
            return None
        value = row["value_text"]
        if self._checksum(value) != row["checksum_sha256"]:
            raise MemoryIntegrityError("stored fact failed its SHA-256 checksum")
        return MemoryRecord(
            namespace=row["namespace"], key=row["key_text"], value=value,
            source=row["source"], confidence=row["confidence"],
            created_at=row["created_at"], updated_at=row["updated_at"],
            checksum_sha256=row["checksum_sha256"],
            metadata=json.loads(row["metadata_json"]),
        )

    def delete(self, key: str, *, namespace: str = "default") -> bool:
        normalized_key = self._normalize_key(key)
        cursor = self._connection.execute(
            "DELETE FROM facts WHERE namespace=? AND normalized_key=?",
            (namespace, normalized_key),
        )
        self._connection.commit()
        return cursor.rowcount > 0

    def count(self, *, namespace: Optional[str] = None) -> int:
        if namespace is None:
            row = self._connection.execute("SELECT COUNT(*) FROM facts").fetchone()
        else:
            row = self._connection.execute(
                "SELECT COUNT(*) FROM facts WHERE namespace=?", (namespace,)
            ).fetchone()
        return int(row[0])

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "ExactHippocampus":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
