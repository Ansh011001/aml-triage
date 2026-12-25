"""Append-only, hash-chained audit log (SQLite).

Each entry's hash covers the previous entry's hash, so editing any old row breaks
the chain. Large tool results are stored once by their own hash in a blobs table,
and the chain only records that hash.
"""
# For timestamps on each log entry.
import datetime as dt
# For SHA-256 fingerprints.
import hashlib
# For turning Python data into text and back.
import json
# For the database file.
import sqlite3
# For compressing big results so the database stays small.
import zlib

# Our shared settings (where audit.db lives).
from . import config as C

# The "previous hash" used by the very first entry, since nothing comes before it.
GENESIS = "GENESIS"


def canonical(obj) -> str:
    """Turn any data into one exact text form, so the same data always gives the same hash."""
    # sort_keys puts dictionary keys in the same order every time.
    # separators removes extra spaces, so spacing can never change the text.
    # default=str turns anything unusual (like dates) into text instead of crashing.
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256(text: str) -> str:
    """Return the SHA-256 fingerprint of a piece of text, as 64 hex characters."""
    # encode() turns text into bytes, which is what hashlib needs.
    return hashlib.sha256(text.encode()).hexdigest()


def entry_hash(prev_hash, run_id, kind, body, ts):
    """The hash of one log entry: built from the previous hash plus everything in this entry."""
    # Join the pieces with | so they cannot blur together, then hash the result.
    return sha256(f"{prev_hash}|{run_id}|{kind}|{body}|{ts}")


class AuditLog:
    """The real audit log, stored in a SQLite file."""

    def __init__(self, path=C.AUDIT_DB, fresh=False):
        # If asked for a fresh log, delete the old file first.
        if fresh and path.exists():
            path.unlink()
        # Open (or create) the database file.
        self.db = sqlite3.connect(path)
        # The log table: one row per event, with its own hash and the previous entry's hash.
        self.db.execute("""CREATE TABLE IF NOT EXISTS log(seq INTEGER PRIMARY KEY, run_id TEXT, kind TEXT,
                           body TEXT, ts TEXT, prev_hash TEXT, hash TEXT)""")
        # The blobs table: big results, stored once, keyed by their hash.
        self.db.execute("CREATE TABLE IF NOT EXISTS blobs(hash TEXT PRIMARY KEY, data BLOB)")
        # An index so we can quickly find every entry for one alert's run.
        self.db.execute("CREATE INDEX IF NOT EXISTS ix_run ON log(run_id)")
        # Find the hash of the newest entry, so the next one links to it.
        row = self.db.execute("SELECT hash FROM log ORDER BY seq DESC LIMIT 1").fetchone()
        # If the log is empty, start the chain from GENESIS.
        self.last = row[0] if row else GENESIS

    def put_blob(self, obj) -> str:
        """Store a big result once and return its hash."""
        # Turn the data into its exact text form.
        text = canonical(obj)
        # Fingerprint it.
        h = sha256(text)
        # Compress and save it. INSERT OR IGNORE skips it if the same result was already stored.
        self.db.execute("INSERT OR IGNORE INTO blobs VALUES (?, ?)", (h, zlib.compress(text.encode(), 6)))
        # Hand back the hash, which is what goes into the chain.
        return h

    def get_blob(self, h):
        """Fetch a stored result by its hash."""
        # Look up the compressed data.
        row = self.db.execute("SELECT data FROM blobs WHERE hash = ?", (h,)).fetchone()
        # Decompress and turn it back into Python data, or None if it is not there.
        return json.loads(zlib.decompress(row[0])) if row else None

    def log(self, run_id, kind, payload, ts=None):
        """Add one entry to the end of the chain and return its hash."""
        # Turn the payload into its exact text form.
        body = canonical(payload)
        # Use the current time in UTC if no time was given.
        ts = ts or dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")
        # Compute this entry's hash from the previous hash and its own content.
        h = entry_hash(self.last, run_id, kind, body, ts)
        # Save the entry, including the previous hash, so anyone can recheck the link later.
        self.db.execute("INSERT INTO log(run_id, kind, body, ts, prev_hash, hash) VALUES (?,?,?,?,?,?)",
                        (run_id, kind, body, ts, self.last, h))
        # This entry is now the newest, so the next one will link to it.
        self.last = h
        # Hand back the hash.
        return h

    def commit(self):
        """Write everything to disk. We call this in batches, because saving after every entry is slow."""
        self.db.commit()

    def entries(self, run_id):
        """Return every entry for one alert's run, in order."""
        # Ask for this run's rows in sequence order.
        cur = self.db.execute("SELECT seq, run_id, kind, body, ts, prev_hash, hash FROM log WHERE run_id = ? ORDER BY seq",
                              (run_id,))
        # Turn each row into a dictionary with named fields.
        return [dict(zip(["seq", "run_id", "kind", "body", "ts", "prev_hash", "hash"], r)) for r in cur]

    def verify_chain(self):
        """Walk the whole log and check every link. Returns (True, None) or (False, first broken seq)."""
        # The first entry must point back to GENESIS.
        prev = GENESIS
        # Go through every entry in order.
        for seq, run_id, kind, body, ts, prev_hash, h in self.db.execute(
                "SELECT seq, run_id, kind, body, ts, prev_hash, hash FROM log ORDER BY seq"):
            # Broken if it does not point to the previous entry, or if its own hash does not match its content.
            if prev_hash != prev or entry_hash(prev_hash, run_id, kind, body, ts) != h:
                return False, seq
            # Move along the chain.
            prev = h
        # Every link checked out.
        return True, None


class NullAudit:
    """A do-nothing log for offline work on training data, where nothing is being decided."""

    def put_blob(self, obj):
        # Still return the hash, so code that uses it keeps working, but store nothing.
        return sha256(canonical(obj))

    def log(self, *a, **k):
        # Accept any entry and ignore it.
        return None

    def commit(self):
        # Nothing to save.
        pass