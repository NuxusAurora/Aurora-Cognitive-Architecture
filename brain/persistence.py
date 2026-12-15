"""Shared transactional SQLite and float32 serialization primitives."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time

import numpy as np


class ConcurrentUpdate(ValueError):
    """A persisted input changed while a candidate was being trained."""


def _enable_wal(db):
    # Concurrent first openers may receive SQLITE_BUSY immediately on a journal-mode upgrade.
    deadline = time.monotonic() + 30
    while True:
        try:
            if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                db.execute("PRAGMA journal_mode=WAL").fetchone()
            return
        except sqlite3.OperationalError as error:
            code = getattr(error, "sqlite_errorcode", None)
            busy = (code & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                    if code is not None else str(error) == "database is locked")
            if not busy or time.monotonic() >= deadline:
                raise
            time.sleep(0.025)


def connect(path, *, readonly=False):
    path = Path(path)
    if readonly:
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
        db.row_factory = sqlite3.Row
        return db
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30, isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        _enable_wal(db)
        db.execute("PRAGMA foreign_keys=ON")
    except BaseException:
        db.close()
        raise
    return db


@contextmanager
def writing(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


def pack(vector):
    return vector.detach().cpu().numpy().astype("<f4", copy=False).tobytes()


def unpack(blob):
    return np.frombuffer(blob, dtype="<f4").copy()
