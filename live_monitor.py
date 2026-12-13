"""Continuous add-only ingestion for an explicitly enrolled local collection.

Keep watcher SHA-256 document IDs. Checkpoints are disposable, never a reason
to replace records or remove a source. No document text in operational state.
"""
from collections import Counter
from contextlib import closing
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import time
import warnings

import chroma_hybrid_retrieval as hybrid
from chroma_hybrid_retrieval import watcher_chunks
from chroma_ingest import _OllamaEmbedder, _vector
from embedding_contract import DEFAULT_EMBEDDING_MODEL as MODEL
import ingest_documents as docs
from ingest_documents import IngestError
from watch_policy import eligible
from drive_scan import iter_files, unavailable

HTML = {".html", ".htm", ".shtml", ".dhtml", ".xhtml"}
COLLECTION = "html_chunks_text_in_documents"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def verify(source):
    if unavailable(docs._lstat(source.absolute_path)):
        raise IngestError("source_unavailable")
    docs.verify_source(source)


def prepare(root, relative, known):
    if not eligible(relative):
        raise IngestError("invalid_path")
    path = root / relative
    docs._reject_linked_ancestors(path)
    info = docs._lstat(path)
    if unavailable(info):
        raise IngestError("source_unavailable")
    raw = docs._read_regular_bytes(path)
    source = docs.SourceFile(
        root, docs._root_key(root), relative, path, hashlib.sha256(raw).hexdigest(),
        info.st_mtime, docs._parser_stamp(relative),
        root_identity=docs._identity(root.stat()), file_identity=docs._identity(info),
        size=info.st_size, mtime_ns=info.st_mtime_ns,
    )
    # Convert only unambiguous text BOMs. Keep the raw fingerprint and
    # reject malformed UTF-16 rather than guessing a legacy code page.
    if path.suffix.lower() != ".docx" and raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        if raw.startswith(b"\xff\xfe\x00\x00"):
            raise IngestError("invalid_encoding")
        try:
            raw = raw.decode("utf-16").encode("utf-8")
        except UnicodeError as exc:
            raise IngestError("invalid_encoding") from exc
    # Compare with historical HTML normalization only to recognize already
    # indexed conversions. Never drop non-ASCII text from a new document.
    if path.suffix.lower() in HTML:
        from bs4 import BeautifulSoup
        from Semantic_chunking import clean_text, split_into_chunks
        soup = BeautifulSoup(docs._decode_utf8(raw), "html.parser")
        text = docs._ensure_text_limit(soup.get_text(separator=" ", strip=True))
        legacy = {digest(c["text"]) for c in split_into_chunks(clean_text(text)) if c["text"]}
        if legacy and legacy <= known:
            return source, {}
        for node in soup.find_all(("head", "template", "noscript", "script", "style", "title")):
            node.decompose()
        text = " ".join(soup.get_text(separator=" ", strip=True).split())
    else:
        sections = docs._parse_sections(source, raw)
        text = "\n".join(value for _, value, _ in sections).strip()
    if not text or "\x00" in text:
        raise IngestError("empty_or_binary")
    from semantic_text_splitter import TextSplitter
    chunks = {}
    # Keep earlier IDs, but never send a long, token-dense block to
    # the 512-token encoder. Split without truncating the source text.
    small = TextSplitter((395, 450))
    for block in TextSplitter((800, 900)).chunks(docs._ensure_text_limit(text)):
        if digest(block.strip()) in known:
            continue
        for part in small.chunks(block):
            part = part.strip()
            if part:
                key = digest(part)
                if key not in known:
                    chunks[key] = part
            if len(chunks) > docs.MAX_CHUNKS:
                raise IngestError("too_many_chunks")
    return source, chunks


def publish(selection, embed, dimension, batch):
    """Retry safe, even when a previous process died after a partial add."""
    if not batch:
        return 0
    for source in {src for _, src in batch.values()}:
        verify(source)
    ids = watcher_chunks(selection, MODEL, list(batch))
    if not ids:
        return 0
    documents = [batch[key][0] for key in ids]
    vectors = [_vector(embed(text)) for text in documents]
    if any(len(v) != dimension for v in vectors):
        raise IngestError("embedding_failed")
    for source in {batch[key][1] for key in ids}:
        verify(source)
    metadata = [
        {"file_name": str(batch[key][1].absolute_path),
         "modification_time": batch[key][1].mtime,
         "watch_sha256": batch[key][1].raw_sha256}
        for key in ids
    ]
    added = watcher_chunks(selection, MODEL, ids, {
        "documents": documents, "embeddings": vectors, "metadatas": metadata,
    })
    if watcher_chunks(selection, MODEL, ids):
        raise IngestError("unverified_write")
    return len(added)


def enrolled(store, collection=COLLECTION, *, selection=None):
    # Reuse the pinned descriptor. Reopening a native client on every idle
    # poll causes bookkeeping writes and competes with read-only MCP calls.
    if selection is None:
        selection = hybrid.persistent_selection(hybrid.open_existing_collection(store, collection))
    with hybrid.store_lock(store), hybrid._open_catalog(selection) as catalog:
        uid = selection["expected_id"]
        current = catalog.collection_id(selection["name"], selection["tenant"], selection["database"])
        if current != uid:
            raise IngestError("enrollment_changed")
        metadata = catalog.metadata(uid)
        if metadata.get("embedding_model") != MODEL or not metadata.get("embedding_model_digest"):
            raise IngestError("embedding_model")
        dimension, = catalog.connection.execute(
            "SELECT dimension FROM collections WHERE id = ?", (uid,)
        ).fetchone()
        if not dimension:
            raise IngestError("embedding_model")
        known = {key for key, in catalog.connection.execute(
            "SELECT embedding_id FROM embeddings WHERE segment_id = ?", (catalog.segment(uid),)
        )}
    return selection, metadata["embedding_model_digest"], dimension, known


def checkpoint(path, status):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(status, pid=os.getpid(), updated=time.time())), encoding="utf-8")
    os.replace(tmp, path)


def signature(relative, size, mtime):
    return digest(os.path.normcase(relative)), size, mtime


def pending(root, db, on_error):
    done = set(db.execute("SELECT key, size, mtime FROM processed"))
    todo = []
    total = 0
    for relative, size, mtime in iter_files(root, on_error=on_error):
        total += 1
        if signature(relative, size, mtime) not in done:
            todo.append((relative, size, mtime))
    # Prioritize fresh edits and short documents during initial backfill.
    todo.sort(key=lambda x: (time.time_ns() - x[2] > 600_000_000_000,
                             Path(x[0]).suffix.lower() in HTML, x[1], x[0]))
    return total, todo


def scan_once(root, selection, model_digest, dimension, known, db, status, report, stop, deferred=None):
    def scan_error():
        status["scan_errors"] += 1

    status.update(phase="scanning", scan_errors=0)
    report()
    total, todo = pending(root, db, scan_error)
    status.update(eligible=total, pending=len(todo), invalid=0, reasons={}, phase="processing")
    report()
    first = time.monotonic()
    batch, ready = {}, []
    errors = Counter()
    if deferred is None:
        deferred = {}
    if deferred:
        still_pending = {signature(*row) for row in todo}
        for sig in set(deferred).difference(still_pending):
            del deferred[sig]

    def failed(code):
        errors[code] += 1
        status.update(invalid=sum(errors.values()), reasons=dict(errors))

    def flush():
        # One changing file must not hold back an entire catch-up pass.
        valid, stale = [], set()
        for source, sig, keys in ready:
            try:
                verify(source)
            except (IngestError, OSError) as error:
                stale.add(source)
                failed(getattr(error, "code", "read_failure"))
                continue
            valid.append((sig, keys))
        for key, (_, source) in list(batch.items()):
            if source in stale:
                del batch[key]
        if batch:
            # Validate the pinned model before every group. Use bounded native
            # transfers and never hold a Chroma lock while generating vectors.
            with closing(_OllamaEmbedder(MODEL, expected_digest=model_digest)) as embed:
                ids = list(batch)
                for start in range(0, len(ids), 256):
                    group = {key: batch[key] for key in ids[start:start+256]}
                    status["added"] += publish(selection, embed, dimension, group)
                    known.update(group)
                    status.update(records=len(known))
                    report()
        # A duplicate may depend on the stale source. Retry that signature
        # unless every chunk was actually confirmed in the collection.
        confirmed = [sig for sig, keys in valid if keys <= known]
        with db:
            db.executemany("INSERT OR REPLACE INTO processed VALUES (?,?,?)", confirmed)
        status["pending"] -= len(confirmed)
        status["records"] = len(known)
        status["checked"] += len(confirmed)
        ready.clear()
        batch.clear()
        report()

    for relative, size, mtime in todo:
        if stop.exists():
            return
        if time.time_ns() - mtime < 5_000_000_000:
            continue
        sig = signature(relative, size, mtime)
        if sig in deferred:
            failed(deferred[sig])
            continue
        try:
            source, parts = prepare(root, relative, known)
            if (size, mtime) != (source.size, source.mtime_ns):
                raise IngestError("source_changed")
            for key, text in parts.items():
                batch.setdefault(key, (text, source))
            ready.append((source, signature(relative, size, mtime), set(parts)))
        except (IngestError, OSError, ValueError, RecursionError) as error:
            code = getattr(error, "code", "parse_or_read_failure")
            if code in {"invalid_encoding", "empty_or_binary", "oversized_text", "too_many_chunks"}:
                deferred[sig] = code
            failed(code)
            continue
        if len(ready) >= 128 or len(batch) >= 192 or (batch and not status["added"]):
            flush()
            if time.monotonic() - first > 300:
                return
    if ready:
        flush()
    status["phase"] = "idle" if not status["pending"] else "deferred"
    report()


def enrollment(root, selection, model_digest, dimension):
    return dict(root_key=docs._root_key(root), collection_id=selection["expected_id"],
                database=list(selection["expected_file_identity"]), model_digest=model_digest,
                dimension=dimension, store_key=digest(selection["path"]))


def run(root, store, state, *, enroll=False):
    # A separate lifetime lock avoids blocking clients between short native calls.
    state.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(state / "instance.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            return 75
        pin, health, stop = (state / name for name in ("enrolled.json", "health.json", "stop"))
        if not enroll and not pin.is_file():
            return 2
        status = dict(added=0, checked=0, phase="starting", started=time.time())
        def report():
            checkpoint(health, status)

        previous = None
        deferred = {}
        while not stop.exists():
            try:
                if not enroll:
                    try:
                        expected = json.loads(pin.read_bytes())
                        if not isinstance(expected, dict):
                            raise ValueError
                    except (OSError, ValueError):
                        status.update(phase="blocked", reason="invalid_enrollment")
                        report()
                        return 2
                physical = docs._physical_root(root)
                if store.resolve().is_relative_to(physical) or state.resolve().is_relative_to(physical):
                    raise IngestError("invalid_root")
                if previous is None:
                    selection, model_digest, dimension, known = enrolled(store)
                else:
                    selection, model_digest, dimension, known = enrolled(store, selection=previous)
                previous = selection
                target = enrollment(physical, selection, model_digest, dimension)
                with closing(_OllamaEmbedder(MODEL, expected_digest=model_digest)):
                    pass
                if enroll:
                    with pin.open("x", encoding="utf-8") as file:
                        json.dump(target, file)
                    return 0
                if target != expected:
                    status.update(phase="blocked", reason="enrollment_changed")
                    report()
                    return 2
                status.update(records=len(known), reason=None)
                with closing(sqlite3.connect(state / (digest(json.dumps(target)) + ".sqlite3"))) as db:
                    db.execute("CREATE TABLE IF NOT EXISTS processed (key TEXT PRIMARY KEY, size INTEGER, mtime INTEGER)")
                    scan_once(physical, selection, model_digest, dimension, known, db, status, report, stop, deferred)
            except Exception as error:
                code = getattr(error, "code", getattr(error, "reason", type(error).__name__))
                blocked = enroll or code in {
                    "embedding_model", "embedding_model_changed", "remote_provider", "invalid_root",
                    "enrollment_changed", "changed",
                }
                status.update(phase="blocked" if blocked else "retry", reason=code)
                report()
                if blocked:
                    return 2
            wait = {"processing": 1, "retry": 60}.get(status["phase"], 45)
            for _ in range(wait):
                if stop.exists():
                    break
                time.sleep(1)
        status.update(phase="stopped")
        report()
        return 0


def main(enroll=False):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    os.environ["ANONYMIZED_TELEMETRY"] = "false"
    root = os.environ.get("EASY_RAG_MONITOR_DIR")
    if not root or not Path(root).is_absolute():
        return 2
    return run(Path(root), Path(__file__).resolve().parent / "chroma",
               hybrid.state_root() / "easy-local-rag" / "monitor", enroll=enroll)
