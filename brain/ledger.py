"""SQLite owns identity, immutable observations and persisted fast-weight factors."""
from contextlib import closing
from pathlib import Path
import uuid

from .domain import Claim, Episode, trusted_source
from .fast_weights import DEFAULT_FAST_METHOD, FAST_METHODS
from .persistence import connect, pack, unpack, writing


def audit_history(path, subject=None, relation=None, event_id=None):
    """Read durable observations even when the original neural model is unavailable."""
    if not Path(path).is_file():
        raise ValueError("No episode ledger at this path")
    with closing(connect(path, readonly=True)) as db:
        return _history(db, subject, relation, event_id)


def _history(db, subject, relation, event_id=None):
    where, args = [], []
    for field, value in (("subject", subject), ("relation", relation), ("id", event_id)):
        if value is not None:
            where.append(f"{field}=?")
            args.append(value)
    clause = " WHERE " + " AND ".join(where) if where else ""
    rows = db.execute("SELECT * FROM episodes" + clause + " ORDER BY occurred,id", args)
    return [Ledger.event(row) for row in rows]


class Ledger:
    def __init__(self, path, signature, *, identity=None):
        self.db = connect(path)
        try:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS identity (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), uuid TEXT, signature TEXT);
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY, text TEXT NOT NULL, source TEXT NOT NULL, origin TEXT NOT NULL,
                    occurred REAL NOT NULL, recorded REAL NOT NULL, confidence REAL NOT NULL,
                    importance REAL NOT NULL, subject TEXT, relation TEXT, value TEXT, positive INTEGER);
                CREATE INDEX IF NOT EXISTS chronology ON episodes(subject,relation,occurred,id);
                CREATE TABLE IF NOT EXISTS synapses (
                    id INTEGER PRIMARY KEY REFERENCES episodes(id), key BLOB NOT NULL,
                    hits INTEGER NOT NULL, last_use REAL NOT NULL, gain REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS fast_options (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), method TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS write_receipts (
                    source TEXT NOT NULL, request_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    episode_id INTEGER NOT NULL REFERENCES episodes(id), PRIMARY KEY(source,request_id));
            """)
            with writing(self.db):
                inserted = self.db.execute("INSERT OR IGNORE INTO identity VALUES (1,?,?)",
                                           (identity or str(uuid.uuid4()), signature)).rowcount
                row = self.db.execute("SELECT * FROM identity").fetchone()
                self.identity = row["uuid"]
                if identity is not None and identity != self.identity:
                    raise ValueError("Episode ledger belongs to a different identity")
                if row["signature"] != signature:
                    raise ValueError("Fast weights belong to a different backbone. Use the original encoder.")
                self.db.execute("INSERT OR IGNORE INTO fast_options VALUES(1,?)",
                                (DEFAULT_FAST_METHOD if inserted else "hebb",))
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def transaction(self):
        return writing(self.db)

    def fast_method(self):
        return self.db.execute("SELECT method FROM fast_options WHERE singleton=1").fetchone()[0]

    def configure_fast(self, method):
        if method not in FAST_METHODS:
            raise ValueError(f"Unknown fast readout {method!r}")
        with self.transaction():
            self.db.execute("UPDATE fast_options SET method=? WHERE singleton=1", (method,))

    def receipt(self, source, request_id, fingerprint):
        row = self.db.execute("SELECT fingerprint,episode_id FROM write_receipts WHERE source=? AND request_id=?",
                              (source, request_id)).fetchone()
        if row is None:
            return None
        if row["fingerprint"] != fingerprint:
            raise ValueError("This request ID was already used for a different observation")
        return row["episode_id"]

    def add(self, text, claim, source, origin, occurred, now, confidence, importance, key, *, receipt=None):
        fields = (claim.subject, claim.relation, claim.value, claim.positive) if claim else (None,) * 4
        with writing(self.db):
            if receipt is not None:
                previous = self.receipt(source, *receipt)
                if previous is not None:
                    return previous
            cursor = self.db.execute("""
                INSERT INTO episodes(text,source,origin,occurred,recorded,confidence,importance,
                                     subject,relation,value,positive) VALUES(?,?,?,?,?,?,?,?,?,?,?)
            """, (text, source, origin, occurred, now, confidence, importance, *fields))
            event_id = cursor.lastrowid
            self.db.execute("INSERT INTO synapses VALUES (?,?,0,?,1)", (event_id, pack(key), now))
            if receipt is not None:
                self.db.execute("INSERT INTO write_receipts VALUES(?,?,?,?)", (source, *receipt, event_id))
        return event_id

    def restore(self, event, key, usage):
        """Restore one immutable observation and its usage inside an import transaction."""
        claim = event.claim
        fields = (claim.subject, claim.relation, claim.value, claim.positive) if claim else (None,) * 4
        self.db.execute("""INSERT INTO episodes
            (id,text,source,origin,occurred,recorded,confidence,importance,subject,relation,value,positive)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (event.id, event.text, event.source, event.origin, event.occurred, event.recorded,
             event.confidence, event.importance, *fields))
        self.db.execute("INSERT INTO synapses(id,key,hits,last_use,gain) VALUES (?,?,?,?,?)",
                        (event.id, pack(key), *usage))

    @staticmethod
    def event(row):
        claim = None
        if row["subject"] is not None:
            claim = Claim(row["subject"], row["relation"], row["value"], bool(row["positive"]))
        return Episode(*(row[k] for k in ("id", "text", "source", "origin", "occurred",
                                          "recorded", "confidence", "importance")), claim)

    def history(self, subject=None, relation=None):
        return _history(self.db, subject, relation)

    def mentions_value(self, text, now, *, normalize=None):
        """Local routing guard. No private field leaves the ledger."""
        if normalize:
            # SQLite lower() does not fold full-width or spaced spellings.
            probe = normalize(text)
            rows = self.db.execute("SELECT value FROM episodes WHERE occurred<=? AND value IS NOT NULL", (now,))
            return any(normalize(value) in probe for value, in rows)
        return self.db.execute("""
            SELECT 1 FROM episodes WHERE occurred<=? AND value IS NOT NULL
            AND instr(lower(?),lower(value))>0 LIMIT 1
        """, (now, text)).fetchone() is not None

    def question_vocabulary(self, now):
        """Trusted names and fields only. Do not expose their pairings or values."""
        rows = self.db.execute("""
            SELECT DISTINCT subject, relation, origin, confidence FROM episodes
            WHERE subject IS NOT NULL AND occurred<=?
        """, (now,))
        subjects, relations = set(), set()
        for subject, relation, origin, confidence in rows:
            if trusted_source(origin, confidence):
                subjects.add(subject)
                relations.add(relation)
        return subjects, relations

    def get(self, event_id):
        row = self.db.execute("SELECT * FROM episodes WHERE id=?", (event_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown episode {event_id}")
        return self.event(row)

    def factors(self, now):
        rows = self.db.execute("""
            SELECT s.*, e.importance FROM synapses s JOIN episodes e ON s.id=e.id
            WHERE e.occurred<=? ORDER BY s.id
        """, (now,))
        return [{**r, "key": unpack(r["key"])} for r in rows]

    def reinforce(self, ids, now):
        self.db.executemany("UPDATE synapses SET hits=hits+1,last_use=max(last_use,?) WHERE id=?",
                            [(now, i) for i in set(ids)])

    def scale_gain(self, event_id, factor):
        with self.transaction():
            cursor = self.db.execute("UPDATE synapses SET gain=gain*? WHERE id=?", (factor, event_id))
            if cursor.rowcount == 0:
                raise ValueError(f"Unknown episode {event_id}")

    def watermark(self):
        return self.db.execute("SELECT coalesce(max(id),0) FROM episodes").fetchone()[0]
