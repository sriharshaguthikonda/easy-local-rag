"""Read-only view of a local Chroma SQLite catalog and one persistent FTS5 index per collection.

The index is derived cache for full-corpus lexical retrieval. It never writes to
the Chroma store: the catalog is attached read-only, and every error names a
reason, never indexed text. Freshness is decided by the collection revision,
``(COUNT(*), max_seq_id)`` of its metadata segment. Every Chroma-mediated write
rewrites the record with a fresh monotonic sequence, so the revision changes on
each addition, deletion and in-place edit and is unaffected by reader opens.
Direct catalog reads are confirmed against the native API once per store and
layout before they are trusted; on any mismatch the store is marked for that
layout and later builds use the supported API instead.
"""
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time


SCHEMA_VERSION = 1
PAGE_SIZE = 8192
QUERY_CACHE_KIB = 4096
BUILD_CACHE_KIB = 8192
BUILD_SECONDS = 900
REBUILD_FRACTION = 0.25
REBUILD_ROWS = 20_000
MAX_ATTEMPTS = 3
PROBE_ROWS = 32
BATCH = 512
PROGRESS_OPS = 50_000
STATE_DIRECTORY = ("easy-local-rag", "lexical-index")
try:
    _CHROMA_VERSION = package_version("chromadb")
except PackageNotFoundError:
    _CHROMA_VERSION = ""

TABLES = (
    "collections", "databases", "tenants", "collection_metadata", "segments",
    "embeddings", "max_seq_id", "embedding_metadata", "embedding_fulltext_search",
)
TABLE_SQL = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID",
    "CREATE TABLE rows (chunk_id TEXT PRIMARY KEY, document TEXT NOT NULL)",
)
SEARCH_SQL = (
    "CREATE VIRTUAL TABLE evidence USING fts5("
    "chunk_id UNINDEXED, document, content='rows', content_rowid='rowid', tokenize='unicode61')",
    "CREATE TRIGGER rows_ai AFTER INSERT ON rows BEGIN "
    "INSERT INTO evidence(rowid, chunk_id, document) VALUES (new.rowid, new.chunk_id, new.document); END",
    "CREATE TRIGGER rows_ad AFTER DELETE ON rows BEGIN "
    "INSERT INTO evidence(evidence, rowid, chunk_id, document) "
    "VALUES ('delete', old.rowid, old.chunk_id, old.document); END",
    "CREATE TRIGGER rows_au AFTER UPDATE OF chunk_id, document ON rows BEGIN "
    "INSERT INTO evidence(evidence, rowid, chunk_id, document) "
    "VALUES ('delete', old.rowid, old.chunk_id, old.document); "
    "INSERT INTO evidence(rowid, chunk_id, document) VALUES (new.rowid, new.chunk_id, new.document); END",
)
# Row sources: the read-only attached catalog, or temp.source filled through
# the supported API when direct reads were rejected for this layout.
DIRECT_ROWS = (
    "SELECT e.embedding_id AS chunk_id, COALESCE(f.string_value, '') AS document "
    "FROM store.embeddings e LEFT JOIN store.embedding_fulltext_search f ON f.rowid = e.id "
    "WHERE e.segment_id = ?"
)
# Chroma 1.0.16 assigns an integer sequence to every metadata row.  A
# published index whose direct reads have already been confirmed can use that
# sequence as a sparse change feed.  The source ID anti-join remains mandatory:
# sequence numbers have gaps and a delete followed by an add can preserve the
# collection count.
DIRECT_INCREMENTAL_PENDING = (
    "INSERT OR REPLACE INTO temp.pending (chunk_id, document) "
    "SELECT e.embedding_id AS chunk_id, COALESCE(f.string_value, '') AS document "
    "FROM store.embeddings e LEFT JOIN store.embedding_fulltext_search f ON f.rowid = e.id "
    "WHERE e.segment_id = ? AND typeof(e.seq_id) = 'integer' AND e.seq_id > ? "
    "AND NOT EXISTS (SELECT 1 FROM main.rows r "
    "WHERE r.chunk_id = e.embedding_id AND r.document = COALESCE(f.string_value, ''))"
)
DIRECT_MISSING = (
    "INSERT OR IGNORE INTO temp.missing (chunk_id) SELECT r.chunk_id FROM main.rows r "
    "WHERE NOT EXISTS ("
    "SELECT 1 FROM store.embeddings e WHERE e.segment_id = ? AND e.embedding_id = r.chunk_id)"
)
DIRECT_DELETE = (
    "DELETE FROM main.rows WHERE chunk_id IN (SELECT chunk_id FROM temp.missing)"
)
PAGED_MISSING = (
    "INSERT OR IGNORE INTO temp.missing (chunk_id) SELECT r.chunk_id FROM main.rows r "
    "WHERE NOT EXISTS ("
    "SELECT 1 FROM temp.source s WHERE s.chunk_id = r.chunk_id)"
)
PAGED_DELETE = (
    "DELETE FROM main.rows WHERE chunk_id IN (SELECT chunk_id FROM temp.missing)"
)
# Chunks over the text limit are indexed, counted, and refused at query time
# exactly where the request-scoped reference refuses them.
OVERSIZED = "SELECT COUNT(*) FROM main.rows WHERE length(CAST(document AS BLOB)) > ?"
PAGED_ROWS = "SELECT chunk_id, document FROM temp.source"
# The source is aliased: an unqualified column inside the subquery would
# resolve to main.rows itself and report every modified document as unchanged.
CHANGED = (
    "INSERT OR REPLACE INTO temp.pending (chunk_id, document) SELECT s.chunk_id, s.document FROM ({rows}) AS s "
    "WHERE NOT EXISTS (SELECT 1 FROM main.rows r WHERE r.chunk_id = s.chunk_id AND r.document = s.document)"
)


class LexicalIndexError(RuntimeError):
    """A lexical index could not be built, verified or searched.

    ``reason`` is one of ``layout``, ``busy``, ``missing``, ``oversized``,
    ``duplicate``, ``limit``, ``budget``, ``corrupt``, ``io`` or ``changed``.
    """

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def _busy(error):
    return getattr(error, "sqlite_errorcode", 0) & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _sql_error(error, default="io"):
    """Classify a SQLite failure without echoing statement text or bound values.

    ``default`` names the reason for an unclassified operational failure: an
    I/O problem on an index file, an unreadable layout in the Chroma catalog.
    """
    if isinstance(error, sqlite3.IntegrityError):
        return LexicalIndexError("duplicate")
    if _busy(error):
        return LexicalIndexError("busy")
    if isinstance(error, sqlite3.DatabaseError) and not isinstance(error, sqlite3.OperationalError):
        return LexicalIndexError("corrupt" if default != "layout" else default)
    code = getattr(error, "sqlite_errorcode", 0) & 0xFF
    if code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
        return LexicalIndexError("corrupt" if default != "layout" else default)
    if code == sqlite3.SQLITE_FULL:
        return LexicalIndexError("limit")
    if code == sqlite3.SQLITE_INTERRUPT or "interrupted" in str(error):
        return LexicalIndexError("budget")
    return LexicalIndexError(default)


def catalog_database(store_path):
    return Path(store_path) / "chroma.sqlite3"


def canonical(store_path):
    return os.path.normcase(str(Path(store_path).resolve()))


def store_directory(state_root, store_path):
    """Directory holding the indexes of one canonical store path."""
    digest = hashlib.sha256(canonical(store_path).encode("utf-8")).hexdigest()[:32]
    return Path(state_root).joinpath(*STATE_DIRECTORY) / digest


def marker(directory, name, layout_key):
    """Say whether a marker file applies to this layout. Markers of other layouts are removed."""
    path = Path(directory) / name
    try:
        if not path.is_file():
            return False
        if path.read_text(encoding="utf-8") != layout_key:
            path.unlink()
            return False
        return True
    except OSError:
        return False


def reject(directory, name, layout_key):
    """Write a marker that applies to exactly this store and layout."""
    try:
        (Path(directory) / name).write_text(layout_key, encoding="utf-8")
    except OSError as error:
        raise LexicalIndexError("io") from error


def discard(path):
    """Remove a derived file. An open file is left for a later prune."""
    try:
        os.remove(path)
    except OSError:
        pass


def _connect(path, *, read_only, cache_kib, max_index_bytes=0, deadline=None):
    uri = Path(path).absolute().as_uri() + ("?mode=ro" if read_only else "?mode=rwc")
    connection = sqlite3.connect(uri, uri=True, timeout=5, isolation_level=None)
    try:
        connection.execute(f"PRAGMA cache_size = -{int(cache_kib)}")
        connection.execute("PRAGMA temp_store = FILE")
        if not read_only:
            connection.execute(f"PRAGMA max_page_count = {int(max_index_bytes) // PAGE_SIZE}")
            connection.execute("PRAGMA secure_delete = ON")
        if deadline is not None:
            # A statement that outlives its budget is interrupted instead of
            # holding the store lock or running unbounded.
            connection.set_progress_handler(lambda: int(time.monotonic() > deadline), PROGRESS_OPS)
        return connection
    except sqlite3.Error as error:
        connection.close()
        raise _sql_error(error) from error


def _attach(connection, database):
    try:
        connection.execute("DETACH DATABASE store")
    except sqlite3.Error:
        pass
    try:
        connection.execute("ATTACH DATABASE ? AS store", (Path(database).absolute().as_uri() + "?mode=ro",))
    except sqlite3.Error as error:
        raise _sql_error(error) from error


def _detach(connection):
    try:
        connection.execute("DETACH DATABASE store")
    except sqlite3.Error:
        pass


class Catalog:
    """Read-only access to the tables of one local Chroma store."""

    def __init__(self, connection, database, identity=None):
        self.connection = connection
        self.database = Path(database)
        self.identity = identity

    @classmethod
    def open(cls, database, identity=None):
        """Open the catalog read-only. Any surprise is reported by reason, never by content."""
        try:
            connection = _connect(database, read_only=True, cache_kib=QUERY_CACHE_KIB)
        except LexicalIndexError as error:
            raise LexicalIndexError("busy" if error.reason == "busy" else "layout") from error
        try:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            if any(table not in tables for table in TABLES):
                raise LexicalIndexError("layout")
            return cls(connection, database, identity)
        except LexicalIndexError:
            if connection is not None:
                connection.close()
            raise
        except (sqlite3.Error, OSError, ValueError, TypeError) as error:
            if connection is not None:
                connection.close()
            # The supported path reports an unreadable store with its own code.
            raise LexicalIndexError("busy" if _busy(error) else "layout") from error


    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.close()

    def _run(self, sql, arguments=()):
        try:
            return self.connection.execute(sql, arguments)
        except sqlite3.Error as error:
            raise LexicalIndexError("busy" if _busy(error) else "layout") from error

    @staticmethod
    def _value(text, integer, real, flag):
        return (
            text if text is not None else integer if integer is not None
            else real if real is not None else bool(flag)
        )

    def collection_id(self, name, tenant, database):
        row = self._run(
            "SELECT c.id FROM collections c JOIN databases d ON d.id = c.database_id "
            "JOIN tenants t ON t.id = d.tenant_id WHERE c.name = ? AND d.name = ? AND t.id = ?",
            (name, database, tenant),
        ).fetchone()
        return row[0] if row else None

    def collection_ids(self):
        return {row[0] for row in self._run("SELECT id FROM collections")}

    def metadata(self, collection_id):
        return {
            key: self._value(text, integer, real, flag)
            for key, text, integer, real, flag in self._run(
                "SELECT key, str_value, int_value, float_value, bool_value "
                "FROM collection_metadata WHERE collection_id = ?", (collection_id,),
            )
        }

    def segment(self, collection_id):
        rows = self._run(
            'SELECT id FROM segments WHERE scope = ? AND "collection" = ?', ("METADATA", collection_id),
        ).fetchall()
        if len(rows) != 1:
            raise LexicalIndexError("layout")
        return rows[0][0]

    def count(self, collection_id):
        return self._run(
            "SELECT COUNT(*) FROM embeddings WHERE segment_id = ?", (self.segment(collection_id),),
        ).fetchone()[0]

    def revision(self, collection_id):
        """Read count and watermark of one collection inside a single read transaction."""
        segment = self.segment(collection_id)
        try:
            self.connection.execute("BEGIN")
            count = self.connection.execute(
                "SELECT COUNT(*) FROM embeddings WHERE segment_id = ?", (segment,),
            ).fetchone()[0]
            row = self.connection.execute(
                "SELECT seq_id FROM max_seq_id WHERE segment_id = ?", (segment,),
            ).fetchone()
            self.connection.execute("COMMIT")
        except sqlite3.Error as error:
            try:
                self.connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise LexicalIndexError("busy" if _busy(error) else "layout") from error
        if row is None or row[0] is None:
            sequence = 0
        elif isinstance(row[0], int):
            sequence = row[0]
        else:
            raise LexicalIndexError("layout")
        return count, sequence

    def sample_ids(self, collection_id, size=PROBE_ROWS):
        """Spread ``size`` record IDs over the segment's row-id range."""
        segment = self.segment(collection_id)
        low, high, count = self._run(
            "SELECT MIN(id), MAX(id), COUNT(*) FROM embeddings WHERE segment_id = ?", (segment,),
        ).fetchone()
        if not count:
            return []
        size = min(size, count)
        span = high - low + 1
        return list(dict.fromkeys(
            self._run(
                "SELECT embedding_id FROM embeddings WHERE segment_id = ? AND id >= ? ORDER BY id LIMIT 1",
                (segment, low + position * span // size),
            ).fetchone()[0]
            for position in range(size)
        ))

    def file_names(self, collection_id):
        """Return the typed ``file_name`` metadata value of every record that has one."""
        segment = self.segment(collection_id)
        low, high, count = self._run(
            "SELECT MIN(id), MAX(id), COUNT(*) FROM embeddings WHERE segment_id = ?", (segment,),
        ).fetchone()
        if not count:
            return {}
        columns = "m.string_value, m.int_value, m.float_value, m.bool_value"
        if high - low + 1 <= 4 * count:
            rows = self._run(
                f"SELECT m.id, {columns} FROM embedding_metadata m "
                "WHERE m.id BETWEEN ? AND ? AND m.key = 'file_name'", (low, high),
            )
        else:
            rows = self._run(
                f"SELECT e.id, {columns} FROM embeddings e JOIN embedding_metadata m ON m.id = e.id "
                "WHERE e.segment_id = ? AND m.key = 'file_name'", (segment,),
            )
        values = {identifier: self._value(text, integer, real, flag) for identifier, text, integer, real, flag in rows}
        return {
            chunk_id: values[identifier]
            for identifier, chunk_id in self._run(
                "SELECT id, embedding_id FROM embeddings WHERE segment_id = ?", (segment,),
            )
            if identifier in values
        }


def identity_of(catalog, collection_id, tenant, database, store_path):
    """Return what makes one collection of one store file unique."""
    return {
        "collection_id": collection_id, "segment_id": catalog.segment(collection_id),
        "store_path": canonical(store_path), "store_identity": json.dumps(list(catalog.identity or ())),
        "tenant": tenant, "database": database,
    }


class Stamp:
    """Identity and revision of a published index. It holds no open file."""

    def __init__(self, path, collection_id, revision):
        self.path = Path(path)
        self.collection_id = collection_id
        self.revision = revision


class LexicalIndex:
    """One index file. Open it only while the store lock is held."""

    def __init__(self, path, connection):
        self.path = Path(path)
        self.connection = connection
        self.meta = dict(connection.execute("SELECT key, value FROM meta"))

    @classmethod
    def open(cls, path, *, write=False, cache_kib=QUERY_CACHE_KIB, max_index_bytes=0, deadline=None):
        connection = None
        try:
            connection = _connect(
                path, read_only=not write, cache_kib=cache_kib,
                max_index_bytes=max_index_bytes, deadline=deadline,
            )
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            required = {"meta", "rows", "evidence", "evidence_config", "evidence_data", "evidence_docsize", "evidence_idx"}
            if version != SCHEMA_VERSION or not required <= tables:
                raise LexicalIndexError("corrupt")
            index = cls(path, connection)
            try:
                count, sequence = index.revision
                valid_counters = count >= 0 and sequence >= 0 and index.oversized >= 0
            except (KeyError, ValueError):
                valid_counters = False
            if index.meta.get("schema_version") != str(SCHEMA_VERSION) or not valid_counters:
                raise LexicalIndexError("corrupt")
            return index
        except LexicalIndexError:
            if connection is not None:
                connection.close()
            raise
        except sqlite3.Error as error:
            if connection is not None:
                connection.close()
            raise _sql_error(error, "corrupt") from error

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.close()

    def _run(self, sql, arguments=()):
        try:
            return self.connection.execute(sql, arguments)
        except sqlite3.Error as error:
            raise _sql_error(error) from error

    @property
    def revision(self):
        return int(self.meta["revision_count"]), int(self.meta["revision_seq"])

    @property
    def count(self):
        return int(self.meta["revision_count"])

    @property
    def physical_count(self):
        """Count materialized source rows without consulting FTS shadow tables."""
        return self._run("SELECT COUNT(*) FROM main.rows").fetchone()[0]

    @property
    def oversized(self):
        """Number of indexed chunks over the text limit."""
        return int(self.meta.get("oversized") or 0)

    def oversized_count(self, max_chunk_bytes):
        return self._run(OVERSIZED, (max_chunk_bytes,)).fetchone()[0]

    def belongs_to(self, identity):
        """Say whether this index was built for exactly this collection of this store."""
        return all(self.meta.get(key) == str(value) for key, value in identity.items())

    def stamp(self, values):
        """Record identity and revision in one transaction."""
        values = {key: str(value) for key, value in values.items()}
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            self.connection.executemany(
                "INSERT INTO meta VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                list(values.items()),
            )
            self.connection.execute("COMMIT")
        except BaseException:
            try:
                self.connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        self.meta.update(values)

    def search(self, match, window):
        """Return ``{chunk_id: -bm25}`` exactly as the request-scoped index does."""
        return {
            key: -score for key, score in self._run(
                "SELECT chunk_id, bm25(evidence) AS score FROM evidence "
                "WHERE evidence MATCH ? ORDER BY score, chunk_id LIMIT ?", (match, window),
            )
        }

    def documents(self, chunk_ids):
        """Yield ``(chunk_id, document)`` for the requested IDs."""
        keys = list(chunk_ids)
        for start in range(0, len(keys), BATCH):
            batch = keys[start:start + BATCH]
            yield from self._run(
                "SELECT chunk_id, document FROM rows WHERE chunk_id IN (%s)" % ",".join("?" * len(batch)), batch,
            )

    def iter_documents(self):
        cursor = self._run("SELECT chunk_id, document FROM rows ORDER BY rowid")
        while True:
            batch = cursor.fetchmany(BATCH)
            if not batch:
                return
            yield from batch


def _prune(directory, catalog):
    """Remove derived files that no longer describe the store. The caller holds this store's lock."""
    now = time.time()
    for path in directory.glob("*.building"):
        try:
            # A build of this store runs outside the lock. Leave young staging
            # files to their owner and drop abandoned ones.
            if now - path.stat().st_mtime > BUILD_SECONDS + 60:
                os.remove(path)
        except OSError:
            pass
    known = catalog.collection_ids()
    for path in directory.glob("*.sqlite"):
        if path.stem not in known:
            discard(path)
    for sibling in directory.parent.iterdir():
        marker = sibling / "store.json"
        if sibling == directory or not sibling.is_dir() or not marker.is_file():
            continue
        try:
            stored = json.loads(marker.read_text(encoding="utf-8")).get("store_path")
        except (OSError, ValueError):
            continue
        # Another store is touched only when its directory is gone for good.
        if stored and not Path(stored).is_dir():
            shutil.rmtree(sibling, ignore_errors=True)


def _in_place(changed, total):
    return changed <= min(max(1, REBUILD_FRACTION * max(total, 1)), REBUILD_ROWS)


def _load_paged(index, fallback_rows, deadline):
    index._run("DROP TABLE IF EXISTS temp.source")
    index._run("CREATE TEMP TABLE source (chunk_id TEXT PRIMARY KEY, document TEXT NOT NULL)")
    for chunk_id, document in fallback_rows():
        if deadline is not None and time.monotonic() > deadline:
            raise LexicalIndexError("budget")
        index._run("INSERT INTO temp.source VALUES (?, ?)", (chunk_id, document))


def _attached_state(index, segment):
    """Read the direct source revision and sequence shape in one snapshot.

    ``max_seq_id`` is the collection watermark, while ``embeddings.seq_id``
    is the sparse per-row change feed.  The latter is checked here rather than
    in a separate catalog connection so a fast reconciliation can never mix a
    watermark from one source snapshot with rows from another.

    The returned ``supported`` flag is deliberately conservative.  A store
    with an old/mixed sequence representation uses the existing full document
    comparison instead of guessing which rows changed.
    """
    try:
        count, row_max, non_integer = index.connection.execute(
            "SELECT COUNT(*), MAX(CASE WHEN typeof(seq_id) = 'integer' THEN seq_id END), "
            "COALESCE(SUM(CASE WHEN typeof(seq_id) = 'integer' THEN 0 ELSE 1 END), 0) "
            "FROM store.embeddings WHERE segment_id = ?", (segment,),
        ).fetchone()
        watermark = index.connection.execute(
            "SELECT seq_id, typeof(seq_id) FROM store.max_seq_id WHERE segment_id = ?", (segment,),
        ).fetchone()
    except sqlite3.Error as error:
        raise _sql_error(error, "layout") from error

    # Catalog.revision treats an absent/null watermark as zero.  Retain that
    # convention for coherency checks, but do not call a non-empty source with
    # a missing watermark incremental-safe.
    if watermark is None or watermark[0] is None:
        sequence = 0
        watermark_integer = watermark is not None and watermark[1] == "integer"
    else:
        sequence = watermark[0]
        watermark_integer = watermark[1] == "integer" and type(sequence) is int
    supported = (
        int(non_integer or 0) == 0
        and (not count or watermark is not None)
        and (not count or watermark_integer)
        and (row_max is None or (watermark_integer and type(row_max) is int and row_max <= sequence))
    )
    return (int(count), sequence), supported


def _stamp_in_transaction(index, revision, max_chunk_bytes):
    """Stamp derived counters before the reconciliation transaction commits."""
    values = {
        "revision_count": revision[0],
        "revision_seq": revision[1],
        "oversized": index.connection.execute(OVERSIZED, (max_chunk_bytes,)).fetchone()[0],
    }
    values = {key: str(value) for key, value in values.items()}
    index.connection.executemany(
        "INSERT INTO meta VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        list(values.items()),
    )
    return values


def reconcile(index, catalog, fallback_rows, max_chunk_bytes, collection_id, deadline, *,
              expected_revision=None, direct_verified=False):
    """Bring an existing index to the catalog revision. The caller holds the store lock.

    Return ``0`` once applied, or the number of changed rows when they exceed
    the in-place bound and the caller should rebuild instead.  ``None`` means
    that the attached source snapshot did not match ``expected_revision``;
    callers must retry through the existing build/retry contract rather than
    stamping a revision that was observed on another connection.
    """
    direct = catalog is not None
    rows = DIRECT_ROWS if direct else PAGED_ROWS
    index._run("CREATE TEMP TABLE IF NOT EXISTS pending (chunk_id TEXT PRIMARY KEY, document TEXT NOT NULL)")
    index._run("CREATE TEMP TABLE IF NOT EXISTS missing (chunk_id TEXT PRIMARY KEY)")
    index._run("DELETE FROM temp.pending")
    index._run("DELETE FROM temp.missing")
    if direct:
        _attach(index.connection, catalog.database)
    try:
        index.connection.execute("BEGIN IMMEDIATE")
        try:
            segment = None
            source_revision = None
            source_count = None
            fast = False
            if direct:
                segment = catalog.segment(collection_id)
                source_revision, sequence_supported = _attached_state(index, segment)
                if expected_revision is not None and source_revision != expected_revision:
                    index.connection.execute("ROLLBACK")
                    return None
                source_count = source_revision[0]
                previous_count, previous_sequence = index.revision
                # direct_verified is the layout-scoped native confirmation
                # written by _confirm.  A missing/mismatched marker gets the
                # old full comparison even when the source happens to expose
                # integer sequences.
                fast = (
                    direct_verified
                    and _CHROMA_VERSION == "1.0.16"
                    and sequence_supported
                    and type(previous_sequence) is int
                    and previous_sequence >= 0
                    and source_revision[1] > previous_sequence
                )
            else:
                _load_paged(index, fallback_rows, deadline)
                source_count = index._run("SELECT COUNT(*) FROM temp.source").fetchone()[0]

            if direct and fast:
                index._run(DIRECT_INCREMENTAL_PENDING, (segment, previous_sequence,))
            else:
                index._run(CHANGED.format(rows=rows), (segment,) if direct else ())

            missing = DIRECT_MISSING if direct else PAGED_MISSING
            missing_arguments = (segment,) if direct else ()
            index._run(missing, missing_arguments)
            deleted = index._run("SELECT COUNT(*) FROM temp.missing").fetchone()[0]
            pending = index._run("SELECT COUNT(*) FROM temp.pending").fetchone()[0]
            changed = deleted + pending
            total = source_count
            if not _in_place(changed, total):
                index.connection.execute("ROLLBACK")
                return changed

            # Count both sides before applying either destructive FTS trigger.
            # This keeps a large change on the rebuild path without taking a
            # long writer hold in the derived file.
            index._run(DIRECT_DELETE if direct else PAGED_DELETE)
            index._run(
                "INSERT INTO rows (chunk_id, document) SELECT chunk_id, document FROM temp.pending WHERE true "
                "ON CONFLICT(chunk_id) DO UPDATE SET document = excluded.document"
            )
            # Do not publish a revision whose materialized rows do not match
            # the attached source count.  Returning a positive change count
            # reuses the existing rebuild path while the transaction is still
            # uncommitted, so neither rows nor metadata can be partially seen.
            if index.physical_count != source_count:
                index.connection.execute("ROLLBACK")
                return max(changed, 1)
            stamped = _stamp_in_transaction(index, source_revision, max_chunk_bytes) if direct else None
            index.connection.execute("COMMIT")
            if stamped:
                index.meta.update(stamped)
            return 0
        except BaseException:
            try:
                index.connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
    finally:
        if direct:
            _detach(index.connection)


def _confirm(index, catalog, collection_id, native):
    """Compare a spread of records with the native API before trusting direct reads."""
    sample = catalog.sample_ids(collection_id)
    if not sample:
        return True
    expected = dict(index.documents(sample))
    page = native().get(ids=sample, include=["documents"])
    return (
        sorted(page["ids"]) == sorted(sample)
        and len(page["ids"]) == len(expected)
        and all(expected.get(key) == (document or "") for key, document in zip(page["ids"], page["documents"], strict=True))
    )


def _stage(directory, collection_id, attempt, catalog, fallback_rows, max_chunk_bytes, max_index_bytes, deadline):
    """Under the store lock: copy raw rows into a new staging file without search structures."""
    path = directory / f"{collection_id}.{os.getpid()}.{attempt}.building"
    direct = catalog is not None
    connection, failure = None, None
    try:
        discard(path)
        connection = _connect(path, read_only=False, cache_kib=BUILD_CACHE_KIB,
                              max_index_bytes=max_index_bytes, deadline=deadline)
        connection.execute(f"PRAGMA page_size = {PAGE_SIZE}")
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        for statement in TABLE_SQL:
            connection.execute(statement)
        if direct:
            _attach(connection, catalog.database)
        connection.execute("BEGIN IMMEDIATE")
        try:
            if direct:
                segment = catalog.segment(collection_id)
                connection.execute("INSERT INTO rows (chunk_id, document) " + DIRECT_ROWS, (segment,))
            else:
                _load_paged(LexicalIndex(path, connection), fallback_rows, deadline)
                connection.execute("INSERT INTO rows (chunk_id, document) SELECT chunk_id, document FROM temp.source")
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
    except LexicalIndexError as error:
        failure = error
    except sqlite3.Error as error:
        failure = _sql_error(error)
        failure.__cause__ = error
    except OSError as error:
        failure = LexicalIndexError("io")
        failure.__cause__ = error
    finally:
        # Close before removing anything: Windows keeps an open file in place.
        if connection is not None:
            if direct:
                _detach(connection)
            connection.close()
    if failure is not None:
        discard(path)
        raise failure
    return path


def _build(path, identity, max_chunk_bytes, deadline, max_index_bytes):
    """Unlocked: add search structures to a staging file, check them and make the file durable."""
    connection = None
    try:
        connection = _connect(path, read_only=False, cache_kib=BUILD_CACHE_KIB,
                              max_index_bytes=max_index_bytes, deadline=deadline)
        # No journal is kept for a disposable staging file; the explicit
        # fsync below is what makes a published index durable.
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = FULL")
        connection.execute("BEGIN IMMEDIATE")
        for statement in SEARCH_SQL:
            connection.execute(statement)
        connection.execute("INSERT INTO evidence(rowid, chunk_id, document) SELECT rowid, chunk_id, document FROM rows")
        # The rank form checks the inverted index against the external content.
        connection.execute("INSERT INTO evidence(evidence, rank) VALUES ('integrity-check', 1)")
        connection.executemany("INSERT INTO meta VALUES (?, ?)", [
            ("schema_version", str(SCHEMA_VERSION)), *identity,
            ("oversized", str(connection.execute(OVERSIZED, (max_chunk_bytes,)).fetchone()[0])),
        ])
        connection.execute("COMMIT")
        connection.close()
        connection = None
        # Windows only syncs a writable handle; nothing is written through it.
        with open(path, "rb+") as handle:
            os.fsync(handle.fileno())
    except sqlite3.Error as error:
        raise _sql_error(error) from error
    except OSError as error:
        raise LexicalIndexError("io") from error
    finally:
        if connection is not None:
            connection.close()


def _publish(staging, path):
    """Replace the published file. No process holds it open: every open happens under the store lock."""
    for attempt in range(3):
        try:
            os.replace(staging, path)
            return
        except PermissionError:
            if attempt == 2:
                raise LexicalIndexError("io")
            time.sleep(0.2 * (attempt + 1))
        except OSError as error:
            raise LexicalIndexError("io") from error


def _current(directory, collection_id, revision, catalog, native, fallback_rows, max_chunk_bytes, max_index_bytes,
             deadline, layout_key, identity, direct):
    """Under the store lock: return a verified stamp for an existing index, or ``None`` to rebuild."""
    path = directory / f"{collection_id}.sqlite"
    if not path.is_file():
        return None
    try:
        index = LexicalIndex.open(path, write=True, cache_kib=QUERY_CACHE_KIB,
                                  max_index_bytes=max_index_bytes, deadline=deadline)
    except LexicalIndexError as error:
        if error.reason not in {"corrupt", "io", "duplicate"}:
            raise
        # Derived state that cannot be read is rebuilt once; a persistent
        # I/O failure fails again during the rebuild.
        discard(path)
        return None
    usable, coherent, rebuilt = True, True, False
    try:
        if not index.belongs_to(identity):
            usable = False
        else:
            try:
                published_count = index.physical_count
            except LexicalIndexError as error:
                if error.reason != "corrupt":
                    raise
                published_count = None
            if published_count != index.count:
                # A published stamp is trustworthy only when its physical
                # source rows agree with the stamped revision count.  Drop
                # the derived file and let ensure() build a fresh one.
                usable = False
            elif index.revision != revision:
                outcome = reconcile(
                    index, catalog if direct else None, fallback_rows, max_chunk_bytes, collection_id, deadline,
                    expected_revision=revision if direct else None,
                    direct_verified=direct and index.meta.get("direct_confirmed") == layout_key,
                )
                if outcome is None:
                    coherent = False
                else:
                    rebuilt = bool(outcome)
                if coherent and not rebuilt and index.revision != revision:
                    index.stamp({
                        "revision_count": revision[0], "revision_seq": revision[1],
                        "oversized": index.oversized_count(max_chunk_bytes),
                    })
            if coherent and usable and direct and index.meta.get("direct_confirmed") != layout_key:
                if _confirm(index, catalog, collection_id, native):
                    index.stamp({"direct_confirmed": layout_key})
                else:
                    reject(directory, "no-direct-read", layout_key)
                    usable = False
    finally:
        # Close before any removal: an open file cannot be replaced on Windows.
        index.close()
    if not usable:
        discard(path)
    return None if not usable or not coherent or rebuilt else Stamp(path, collection_id, revision)


def _finish(staging, staged, view, native, fallback_rows, max_chunk_bytes, max_index_bytes, deadline,
            store_path, tenant, database, layout_key):
    """Under the store lock: bring a built staging index to the current revision and confirm it.

    Return the revision when it may be published, ``None`` when the store moved
    too far and the build must repeat, or ``False`` when direct reads failed
    their native confirmation.
    """
    collection_id, revision, direct = staged
    index = LexicalIndex.open(staging, write=True, cache_kib=BUILD_CACHE_KIB,
                              max_index_bytes=max_index_bytes, deadline=deadline)
    try:
        current = view.revision(collection_id)
        if current != revision:
            outcome = reconcile(
                index, view if direct else None, fallback_rows, max_chunk_bytes, collection_id, deadline,
                expected_revision=current if direct else None,
                direct_verified=False,
            )
            if outcome is None or outcome:
                return None
            # Direct reconciliation stamps the rows and source revision in the
            # same index transaction.  Use that attached-snapshot revision for
            # publication instead of the earlier catalog connection's value.
            if direct:
                current = index.revision
        values = identity_of(view, collection_id, tenant, database, store_path)
        values.update(
            revision_count=current[0], revision_seq=current[1], direct_confirmed="",
            oversized=index.oversized_count(max_chunk_bytes),
        )
        if direct and _confirm(index, view, collection_id, native):
            values["direct_confirmed"] = layout_key
        index.stamp(values)
    finally:
        index.close()
    if direct and not index.meta.get("direct_confirmed"):
        return False
    return current


def ensure(directory, store_path, name, tenant, database, *, catalog, lock, native, fallback_rows,
           max_chunk_bytes, max_index_bytes, layout_key, build_seconds=BUILD_SECONDS):
    """Return the ``Stamp`` of an index whose rows equal the collection at its current revision.

    ``catalog()`` opens the guarded read-only catalog, ``lock()`` is the store
    lock context manager, ``native()`` opens the collection through the
    supported API and ``fallback_rows()`` yields ``(chunk_id, document)``
    through it. All are called only while the lock is held. The stamp holds no
    open file, so the caller reopens it under its own lock hold.
    """
    directory = Path(directory)
    deadline = time.monotonic() + build_seconds
    staging = None
    staged = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        with lock(), catalog() as view:
            if attempt == 1:
                # The directory and store marker are derived state, but they
                # still carry the identity used by the persistent reader.
                # Set them up in this existing fenced hold so a pending
                # ingestion journal cannot be observed or mutated before the
                # first native/catalog guard.
                directory.mkdir(parents=True, exist_ok=True)
                recorded = json.dumps({"store_path": canonical(store_path)})
                marker_path = directory / "store.json"
                if not marker_path.is_file() or marker_path.read_text(encoding="utf-8") != recorded:
                    marker_path.write_text(recorded, encoding="utf-8")
            try:
                _prune(directory, view)
            except LexicalIndexError:
                pass
            collection_id = view.collection_id(name, tenant, database)
            if collection_id is None:
                raise LexicalIndexError("missing")
            revision = view.revision(collection_id)
            if staging is None:
                direct = not marker(directory, "no-direct-read", layout_key)
                stamp = _current(directory, collection_id, revision, view, native, fallback_rows, max_chunk_bytes,
                                 max_index_bytes, deadline, layout_key,
                                 identity_of(view, collection_id, tenant, database, store_path), direct)
                if stamp is not None:
                    return stamp
                staging = _stage(directory, collection_id, attempt, view if direct else None, fallback_rows,
                                 max_chunk_bytes, max_index_bytes, deadline)
                staged = [collection_id, revision, direct]
        # Unlocked: nobody can publish or read this store's index meanwhile.
        try:
            _build(staging, [("revision_count", str(staged[1][0])), ("revision_seq", str(staged[1][1]))],
                   max_chunk_bytes, deadline, max_index_bytes)
        except BaseException:
            discard(staging)
            raise
        with lock(), catalog() as view:
            if view.collection_id(name, tenant, database) != staged[0]:
                discard(staging)
                staging = None
                continue
            try:
                outcome = _finish(staging, staged, view, native, fallback_rows, max_chunk_bytes, max_index_bytes,
                                  deadline, store_path, tenant, database, layout_key)
            except BaseException:
                discard(staging)
                raise
            if outcome is None or outcome is False:
                if outcome is False:
                    reject(directory, "no-direct-read", layout_key)
                discard(staging)
                staging = None
                continue
            try:
                _publish(staging, directory / f"{staged[0]}.sqlite")
            except BaseException:
                discard(staging)
                raise
            return Stamp(directory / f"{staged[0]}.sqlite", staged[0], outcome)
    raise LexicalIndexError("changed")


def current(stamp, catalog):
    """Under the store lock: say whether the published index still matches the collection revision."""
    return catalog.revision(stamp.collection_id) == stamp.revision


def eligible(index, filter_text, file_names, where_ids, matches_filter, max_chunk_bytes=None):
    """Yield chunk IDs eligible for a filtered search, in store order.

    With ``max_chunk_bytes`` an eligible chunk over the text limit refuses the
    search, as the request-scoped reference does while it indexes.
    """
    for chunk_id, document in index.iter_documents():
        if where_ids is not None and chunk_id not in where_ids:
            continue
        if filter_text and not matches_filter(
            {"file_name": None if file_names is None else file_names.get(chunk_id)}, document, filter_text
        ):
            continue
        if max_chunk_bytes is not None and len(document.encode("utf-8")) > max_chunk_bytes:
            raise LexicalIndexError("oversized")
        yield chunk_id
