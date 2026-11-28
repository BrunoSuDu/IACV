"""Local gallery of enrolled names and L2-normalised mean embeddings."""
from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Collection
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from .recognition import EMBEDDING_SIZE, unit_vector

MAX_ENROLLED = 19
# Bump when the enrollment template or matching score changes.
MATCHING_VERSION = 1
_TEMPLATE_DTYPE = np.dtype("<f4")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS templates (
    name TEXT PRIMARY KEY,
    vector BLOB NOT NULL,
    encoder_id TEXT NOT NULL,
    revision TEXT NOT NULL
)
"""


def check_enrollment_name(name: str, names: Collection[str], *, replace: bool) -> None:
    if name in names:
        if not replace:
            raise ValueError(f"{name!r} is already enrolled. Use --replace to replace its template.")
    elif len(names) >= MAX_ENROLLED:
        raise ValueError(f"The gallery is full ({MAX_ENROLLED} people).")


def enrollment_template(embeddings: list[np.ndarray]) -> np.ndarray:
    template = unit_vector(np.mean(embeddings, axis=0))
    if template is None or template.shape != (EMBEDDING_SIZE,):
        raise ValueError("The enrollment frames did not produce a usable template.")
    return template.astype(_TEMPLATE_DTYPE, copy=False)


@dataclass(frozen=True)
class GallerySnapshot:
    names: tuple[str, ...]
    vectors: np.ndarray
    version: str
    encoder_id: str | None

    def match(self, embedding: np.ndarray | None) -> tuple[str | None, float | None]:
        if not self.names or embedding is None:
            return None, None
        scores = self.vectors @ embedding
        index = int(np.argmax(scores))
        return self.names[index], float(np.clip(scores[index], -1.0, 1.0))


class Gallery:
    def __init__(self, directory: Path):
        self.path = (directory / "templates.sqlite3").resolve()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA secure_delete = ON")
        return db

    def snapshot(self) -> GallerySnapshot:
        rows = []
        if self.path.exists():
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("BEGIN")
                if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'templates'").fetchone():
                    rows = db.execute(
                        "SELECT name, vector, encoder_id, revision FROM templates ORDER BY name"
                    ).fetchall()

        version = hashlib.sha256("".join(row[3] for row in rows).encode("ascii")).hexdigest()
        vectors = (
            np.stack([np.frombuffer(row[1], dtype=_TEMPLATE_DTYPE) for row in rows])
            if rows
            else np.empty((0, EMBEDDING_SIZE), dtype=_TEMPLATE_DTYPE)
        )
        return GallerySnapshot(tuple(row[0] for row in rows), vectors, version, rows[0][2] if rows else None)

    def enroll(
        self, name: str, embeddings: list[np.ndarray], encoder_id: str, *,
        replace: bool = False,
    ) -> None:
        template = enrollment_template(embeddings)

        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(_SCHEMA)
            names = dict(db.execute("SELECT name, encoder_id FROM templates"))
            if any(stored_id != encoder_id for stored_id in names.values()):
                raise ValueError("The gallery uses a different alignment or embedding model.")
            check_enrollment_name(name, names, replace=replace)
            db.execute(
                """INSERT INTO templates (name, vector, encoder_id, revision) VALUES (?, ?, ?, ?)
                   ON CONFLICT(name) DO UPDATE SET vector = excluded.vector,
                       encoder_id = excluded.encoder_id, revision = excluded.revision""",
                (name, template.tobytes(), encoder_id, uuid4().hex),
            )

    def delete(self, name: str) -> bool:
        if not self.path.exists():
            return False
        with closing(self._connect()) as db, db:
            db.execute(_SCHEMA)
            return db.execute("DELETE FROM templates WHERE name = ?", (name,)).rowcount > 0

    def clear(self) -> int:
        if not self.path.exists():
            return 0
        with closing(self._connect()) as db, db:
            db.execute(_SCHEMA)
            return db.execute("DELETE FROM templates").rowcount
