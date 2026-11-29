"""The store: one SQLite table of objects, plus an append-only event log of who wrote what, and when, which is the trace.

Every update names the version it read, so two parts can't overwrite each other's work.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    spec TEXT NOT NULL,
    status TEXT NOT NULL,
    version INTEGER NOT NULL,
    PRIMARY KEY (kind, name)
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    tick INTEGER NOT NULL,
    actor TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    change TEXT NOT NULL
);
"""


class Conflict(Exception):
    """The object already exists, or changed since it was read."""


@dataclass(frozen=True)
class Record:
    kind: str
    name: str
    spec: dict[str, Any]
    status: dict[str, Any]
    version: int

    @property
    def phase(self) -> str | None:
        return self.status.get("phase")


class Store:
    def __init__(self, path: str | Path, now: Callable[[], int], after_write: Callable[[], None] | None = None) -> None:
        self._db = sqlite3.connect(str(path))
        self._db.executescript(SCHEMA)
        self._now = now
        self._after_write = after_write or (lambda: None)
        self.admit: Callable[[str, dict[str, Any]], list[str]] = lambda kind, spec: []
        self.check_move: Callable[[str, str | None, str, str], None] = lambda kind, source, target, actor: None

    def create(self, kind: str, name: str, spec: BaseModel, actor: str, status: dict[str, Any]) -> Record:
        """Admission runs first; a rejected object is stored with its reasons."""
        data = spec.model_dump(mode="json")
        reasons = self.admit(kind, data)
        if reasons:
            status = {**status, "phase": "rejected", "reasons": reasons}
        try:
            with self._db:
                self._db.execute("INSERT INTO objects VALUES (?, ?, ?, ?, 1)", (kind, name, json.dumps(data), json.dumps(status)))
                self.check_move(kind, "new", status["phase"], actor)
                self._log(actor, kind, name, 1, {"spec": data, "status": status})
        except sqlite3.IntegrityError as error:
            raise Conflict(f"{kind} {name} already exists") from error
        self._after_write()
        return Record(kind, name, data, status, 1)

    def update(self, record: Record, actor: str, **status: Any) -> Record:
        """Change an object's status, only if nobody changed it since `record` was read."""
        merged = {**record.status, **status}
        version = record.version + 1
        with self._db:
            cursor = self._db.execute(
                "UPDATE objects SET status = ?, version = ? WHERE kind = ? AND name = ? AND version = ?",
                (json.dumps(merged), version, record.kind, record.name, record.version),
            )
            if cursor.rowcount != 1:
                raise Conflict(f"{record.kind} {record.name} changed since version {record.version}")
            if "phase" in status and status["phase"] != record.phase:
                self.check_move(record.kind, record.phase, status["phase"], actor)
            self._log(actor, record.kind, record.name, version, {"status": status})
        self._after_write()
        return Record(record.kind, record.name, record.spec, merged, version)

    def get(self, kind: str, name: str) -> Record | None:
        row = self._db.execute("SELECT kind, name, spec, status, version FROM objects WHERE kind = ? AND name = ?", (kind, name)).fetchone()
        return self._record(row) if row else None

    def list(self, kind: str, phase: str | Iterable[str] | None = None) -> list[Record]:
        rows = self._db.execute("SELECT kind, name, spec, status, version FROM objects WHERE kind = ? ORDER BY rowid", (kind,))
        records = [self._record(row) for row in rows]
        if phase is None:
            return records
        phases = {phase} if isinstance(phase, str) else set(phase)
        return [record for record in records if record.phase in phases]

    def events(self) -> list[dict[str, Any]]:
        rows = self._db.execute("SELECT seq, tick, actor, kind, name, version, change FROM events ORDER BY seq")
        return [
            {"seq": seq, "tick": tick, "actor": actor, "kind": kind, "name": name, "version": version, "change": json.loads(change)}
            for seq, tick, actor, kind, name, version, change in rows
        ]

    @staticmethod
    def rebuild(path: str | Path, events: list[dict[str, Any]], upto: int) -> None:
        """Write the store as it stood after event `upto`, from its event log, such as a recording's: where a branch starts."""
        objects: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any], int]] = {}
        db = sqlite3.connect(str(path))
        db.executescript(SCHEMA)
        with db:
            for event in (event for event in events if event["seq"] <= upto):
                spec, status, _ = objects.get((event["kind"], event["name"]), ({}, {}, 0))
                change = event["change"]
                objects[event["kind"], event["name"]] = (change.get("spec", spec), {**status, **change["status"]}, event["version"])
                db.execute(
                    "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (event["seq"], event["tick"], event["actor"], event["kind"], event["name"], event["version"], json.dumps(change)),
                )
            db.executemany("INSERT INTO objects VALUES (?, ?, ?, ?, ?)", [(*key, json.dumps(spec), json.dumps(status), version) for key, (spec, status, version) in objects.items()])
        db.close()

    def copy_to(self, path: str | Path) -> None:
        target = sqlite3.connect(str(path))
        with target:
            self._db.backup(target)
        target.close()

    def close(self) -> None:
        self._db.close()

    def _log(self, actor: str, kind: str, name: str, version: int, change: dict[str, Any]) -> None:
        self._db.execute(
            "INSERT INTO events (tick, actor, kind, name, version, change) VALUES (?, ?, ?, ?, ?, ?)",
            (self._now(), actor, kind, name, version, json.dumps(change)),
        )

    @staticmethod
    def _record(row: tuple[str, str, str, str, int]) -> Record:
        kind, name, spec, status, version = row
        return Record(kind, name, json.loads(spec), json.loads(status), version)
