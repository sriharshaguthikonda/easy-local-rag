"""Native Chroma cases for the persistent lexical index (issue #90).

Run in isolation by tests/test_chroma_lexical_index.py. Every ranking assertion
compares the persistent path with the request-scoped ``capture()`` oracle on
the same store. Bounds and recovery are driven in-process through ``ensure``,
because a parent monkeypatch cannot reach the capture process. No provider is
called and no document text is printed.
"""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import chromadb
import pytest
from chromadb.config import Settings

import chroma_hybrid_retrieval as hybrid
import chroma_lexical_index as lexical
from embedding_contract import DEFAULT_EMBEDDING_MODEL


TENANT, DATABASE = "default_tenant", "default_database"
OPTIONS = dict(
    top_k=5, additional=2, diversity=0.5, vector_weight=0.5, lexical_weight=0.4,
    words=["tok1"], keyword_weight=0.3, phrase_weight=0.2, phrase="tok1",
)
LEXICAL_ONLY = dict(vector_weight=0, lexical_weight=1, top_k=5, additional=0)
QUERIES = ["tok1", "w3 w7", "zzznothing"]
FILTERS = (
    {"where": {"category": "odd"}},
    {"filter_text": "DOC03"},
    {"where": {"category": "even"}, "filter_text": "doc01"},
)


@pytest.fixture
def store(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "store"), settings=Settings(anonymized_telemetry=False))
    return client.create_collection(
        "synthetic_lexical", embedding_function=None, metadata={"embedding_model": DEFAULT_EMBEDDING_MODEL},
    )


def path_of(target):
    return str(target._client.get_settings().persist_directory)


def index_dir(target):
    return lexical.store_directory(hybrid.state_root(), path_of(target))


def index_path(target):
    return index_dir(target) / f"{target.id}.sqlite"


def _rows(count, start=0, tag="tok"):
    vocabulary = [f"w{index}" for index in range(40)]
    keys = [f"row-{index:05}" for index in range(start, start + count)]
    documents = [
        " ".join(vocabulary[(index * 7 + step * 11) % len(vocabulary)] for step in range(index % 9 + 3))
        + f" {tag}{index % 5}"
        for index in range(start, start + count)
    ]
    # Unique vectors keep ANN candidates identical in every process; tied
    # vectors are returned in an arbitrary subset when n_results is a bound.
    vectors = [[1.0, index / (start + count + 1.0)] for index in range(start, start + count)]
    metadatas = [
        {"file_name": f"doc{index % 6:02}.txt", "category": "even" if index % 2 else "odd"}
        for index in range(start, start + count)
    ]
    return keys, documents, vectors, metadatas


def _add(target, count, start=0, tag="tok"):
    keys, documents, vectors, metadatas = _rows(count, start, tag)
    target.add(ids=keys, documents=documents, embeddings=vectors, metadatas=metadatas)
    return keys


def reference(target, query, **extra):
    """The verified request-scoped implementation on the same collection."""
    options = {**OPTIONS, **extra}
    embedding = [1.0, 0.0] if options["vector_weight"] > 0 else None
    return hybrid.capture(target, query, embedding=embedding, **options)


def indexed(target, query, **extra):
    options = {**OPTIONS, **extra}
    embed = (lambda: [1.0, 0.0]) if options["vector_weight"] > 0 else None
    return hybrid.search_collection(
        target, query, embedding_model=DEFAULT_EMBEDDING_MODEL, embed=embed, **options,
    )


def matches_reference(target, label, exact=False, filters=False, **extra):
    """Compare the persistent path with the reference.

    Chroma's approximate vector search is not reproducible in a fresh reader
    once rows have been replaced or deleted, so after such a write only the
    exact legs are asserted: lexical-only results and filtered results, whose
    vector leg ranks the eligible stored vectors exactly. Hybrid equality is
    asserted only while the vector search is reproducible.
    """
    options = [LEXICAL_ONLY] if exact else [{}, {"where": {"category": "odd"}}]
    if not exact and filters:
        options += list(FILTERS)
    cases = [(query, {**extra, **settings}) for settings in options for query in QUERIES]
    if exact and filters:
        cases.extend(("tok1 w3", {**extra, **settings}) for settings in FILTERS)
    if exact:
        # The pre-write Rust client's segment cache can still hold old vectors.
        output = _remote("""
import json
from chroma_hybrid_retrieval import capture
target = client.get_collection(sys.argv[2], embedding_function=None)
results = []
for query, options in json.loads(sys.argv[3]):
    embedding = [1.0, 0.0] if options["vector_weight"] > 0 else None
    results.append(capture(target, query, embedding=embedding, **options))
print(json.dumps(results))
""", path_of(target), target.name, json.dumps([(query, {**OPTIONS, **settings}) for query, settings in cases]))
        expected_results = json.loads(output)
    else:
        expected_results = [reference(target, query, **settings) for query, settings in cases]
    for (query, settings), expected in zip(cases, expected_results, strict=True):
        got = indexed(target, query, **settings)
        assert got == expected, (
            label, query, settings, [(row["chunk_id"], row["final_score"]) for row in expected],
            [(row["chunk_id"], row["final_score"]) for row in got],
        )


def _selection(target):
    return hybrid._read_selection(path_of(target), target.name)


def _ensure_for(target, **overrides):
    """Run ``ensure`` in this process with the fixture's own native collection."""
    selection = _selection(target)
    directory, scope = hybrid._lexical_scope(selection)
    arguments = dict(
        catalog=lambda: hybrid._open_catalog(selection), lock=lambda: hybrid.store_lock(selection["path"]),
        native=lambda: target, fallback_rows=lambda: iter(()),
        max_chunk_bytes=hybrid.MAX_CHUNK_BYTES, max_index_bytes=hybrid.MAX_INDEX_BYTES, layout_key=scope,
    )
    arguments.update(overrides)
    return lexical.ensure(directory, selection["path"], target.name, TENANT, DATABASE, **arguments)


def _remote(statement, path, *arguments):
    """Run Chroma writes in a short-lived process that never takes the store lock."""
    program = """
import sys
import chromadb
from chromadb.config import Settings
client = chromadb.PersistentClient(path=sys.argv[1], settings=Settings(anonymized_telemetry=False))
""" + statement
    result = subprocess.run([sys.executable, "-c", program, path, *arguments], capture_output=True, text=True, timeout=240)
    assert result.returncode == 0, result.stderr[-400:]
    return result.stdout


def _probe_lock(path):
    """Acquire the store's advisory lock without waiting. False means another holder has it."""
    import msvcrt

    digest = hashlib.sha256(hybrid.canonical_store_path(path).encode("utf-8")).hexdigest()
    lock_dir = hybrid.state_root() / "easy-local-rag" / "chroma-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = (lock_dir / f"{digest}.lock").open("a+b", buffering=0)
    try:
        if lock.tell() == 0:
            lock.write(b"\0")
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        return True
    finally:
        lock.close()


def test_warm_search_reuses_the_index_without_reading_rows(store, monkeypatch):
    _add(store, 400)
    expected = reference(store, "tok1")
    assert indexed(store, "tok1") == expected

    def forbidden(*_args, **_kwargs):
        raise AssertionError("a current index was staged or reconciled")

    stamp = _ensure_for(store)
    monkeypatch.setattr(lexical, "_stage", forbidden)
    monkeypatch.setattr(lexical, "reconcile", forbidden)
    again = _ensure_for(store)
    assert again.path == stamp.path and again.revision == stamp.revision
    assert sorted(path.name for path in index_dir(store).iterdir()) == sorted(["store.json", f"{store.id}.sqlite"])
    monkeypatch.undo()

    keys = _add(store, 5, start=1000, tag="fresh")
    assert _ensure_for(store).revision != stamp.revision
    assert {row["chunk_id"] for row in indexed(store, "fresh1", **LEXICAL_ONLY)} == {
        key for key in keys if int(key[4:]) % 5 == 1
    }
    assert not list(index_dir(store).glob("*.building"))


def test_indexed_search_equals_the_reference_across_every_mutation(store):
    keys = _add(store, 120)
    matches_reference(store, "cold", filters=True)
    path, name = path_of(store), store.name

    # A lexical hit outside every vector candidate joins the fused result.
    _remote("""
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.add(ids=["needle", "decoy"], documents=["quietlexeme evidence"] * 2,
               embeddings=[[0.0, 1.0], [1.0, 0.0]], metadatas=[{"file_name": "same.txt"}] * 2)
""", path, name)
    assert [row["chunk_id"] for row in indexed(store, "quietlexeme", **LEXICAL_ONLY)][:1] == ["decoy"]
    matches_reference(store, "add", exact=True, filters=True)

    _remote("""
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.delete(ids=["decoy"])""", path, name)
    assert [row["chunk_id"] for row in indexed(store, "quietlexeme", **LEXICAL_ONLY)][:1] == ["needle"]
    matches_reference(store, "delete", exact=True, filters=True)

    _remote("""
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.update(ids=["%s"], documents=["rewritten passage tok1"], embeddings=[[1.0, 0.0]])
""" % keys[3], path, name)
    assert store.count() == 121
    matches_reference(store, "same-count edit", exact=True, filters=True)

    _remote("""
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.upsert(ids=["%s"], documents=["upserted passage w3"], embeddings=[[0.0, 1.0]],
                  metadatas=[{"file_name": "up.txt", "category": "even"}])
""" % keys[4], path, name)
    matches_reference(store, "upsert", exact=True, filters=True)

    _remote("""
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.update(ids=["%s"], metadatas=[{"file_name": "renamed.txt", "category": "odd"}])
""" % keys[5], path, name)
    matches_reference(store, "metadata-only update", exact=True, filters=True)

    client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    client.delete_collection(store.name)
    replacement = client.create_collection(store.name, embedding_function=None,
                                           metadata={"embedding_model": DEFAULT_EMBEDDING_MODEL})
    _add(replacement, 40)
    with pytest.raises(hybrid.RetrievalError, match="collection changed"):
        indexed(store, "tok1")
    current = hybrid.search_store(path, replacement.name, "tok1")
    assert current and {row["collection_id"] for row in current} == {str(replacement.id)}


def test_uncoordinated_writer_in_another_process_is_visible_on_next_query(store):
    _add(store, 60)
    matches_reference(store, "before the uncoordinated writer")
    _remote("""
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.add(ids=["outside"], documents=["externallexeme arrives"], embeddings=[[0.0, 1.0]],
               metadatas=[{"file_name": "outside.txt", "category": "odd"}])
collection.delete(ids=["row-00000"])
collection.update(ids=["row-00001"], documents=["externallexeme replaces"], embeddings=[[0.0, 1.0]])
""", path_of(store), store.name)
    for query in ("externallexeme", "tok1"):
        got = indexed(store, query, **LEXICAL_ONLY)
        assert got == reference(store, query, **LEXICAL_ONLY)
    outside = indexed(store, "externallexeme", **LEXICAL_ONLY)
    assert {row["chunk_id"] for row in outside} == {"outside", "row-00001"}
    assert "row-00000" not in {row["chunk_id"] for row in indexed(store, "row-00000", **LEXICAL_ONLY)}


def test_sparse_reconcile_hydrates_new_sequences_and_uses_ids_for_same_count_replacement(store, monkeypatch):
    keys = _add(store, 80)
    stamp = _ensure_for(store)
    with lexical.LexicalIndex.open(stamp.path) as index:
        previous_revision = index.revision
        previous_rowid = index.connection.execute(
            "SELECT rowid FROM rows WHERE chunk_id = ?", (keys[0],),
        ).fetchone()[0]

    # If the old all-document source were selected, this deliberately invalid
    # statement would fail.  A confirmed direct index should use only rows
    # whose native sequence is newer than its persisted watermark.
    original_direct_rows = lexical.DIRECT_ROWS
    monkeypatch.setattr(lexical, "DIRECT_ROWS", "SELECT this_is_not_a_source")
    _remote("""
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.add(ids=["sparse-new"], documents=["sparse token"], embeddings=[[0.0, 1.0]],
               metadatas=[{"file_name": "sparse.txt"}])
""", path_of(store), store.name)
    updated = _ensure_for(store)
    assert updated.revision[1] > previous_revision[1]
    with lexical.LexicalIndex.open(updated.path) as index:
        assert index.connection.execute(
            "SELECT document FROM rows WHERE chunk_id = 'sparse-new'",
        ).fetchone()[0] == "sparse token"
        assert index.connection.execute(
            "SELECT rowid FROM rows WHERE chunk_id = ?", (keys[0],),
        ).fetchone()[0] == previous_rowid

    # Deleting one ID and adding another leaves COUNT unchanged.  The source
    # ID anti-join must still remove the old row while the sequence filter
    # hydrates the new one.
    _remote("""
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.delete(ids=[sys.argv[3]])
collection.add(ids=["same-count-new"], documents=["same count token"], embeddings=[[0.0, 1.0]],
               metadatas=[{"file_name": "replacement.txt"}])
""", path_of(store), store.name, keys[1])
    replaced = _ensure_for(store)
    with lexical.LexicalIndex.open(replaced.path) as index:
        ids = {row[0] for row in index.connection.execute("SELECT chunk_id FROM rows")}
    assert keys[1] not in ids and "same-count-new" in ids
    monkeypatch.setattr(lexical, "DIRECT_ROWS", original_direct_rows)

    # A metadata-only write advances the source watermark but leaves the
    # document unchanged.  Reconcile directly with a guard trigger so an
    # accidental document UPDATE (and its FTS trigger) fails this case.
    _remote("""
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.update(ids=[sys.argv[3]], metadatas=[{"file_name": "metadata-only.txt"}])
""", path_of(store), store.name, keys[2])
    selection = _selection(store)
    with hybrid._open_catalog(selection) as catalog, lexical.LexicalIndex.open(
        replaced.path, write=True, max_index_bytes=hybrid.MAX_INDEX_BYTES,
    ) as index:
        before_metadata_rowid = index.connection.execute(
            "SELECT rowid FROM rows WHERE chunk_id = ?", (keys[2],),
        ).fetchone()[0]
        index.connection.execute(
            "CREATE TRIGGER reject_document_update BEFORE UPDATE OF document ON rows "
            "BEGIN SELECT RAISE(ABORT, 'unexpected document update'); END"
        )
        revision = catalog.revision(str(store.id))
        assert lexical.reconcile(
            index, catalog, lambda: iter(()), hybrid.MAX_CHUNK_BYTES, str(store.id), None,
            expected_revision=revision, direct_verified=True,
        ) == 0
        assert index.connection.execute(
            "SELECT rowid FROM rows WHERE chunk_id = ?", (keys[2],),
        ).fetchone()[0] == before_metadata_rowid
        index.connection.execute("DROP TRIGGER reject_document_update")
    assert _ensure_for(store).revision == revision


def test_published_row_count_mismatch_rebuilds_before_trusting_the_stamp(store):
    _add(store, 24)
    stamp = _ensure_for(store)
    with lexical.LexicalIndex.open(stamp.path, write=True, max_index_bytes=hybrid.MAX_INDEX_BYTES) as index:
        victim = index.connection.execute("SELECT chunk_id FROM rows ORDER BY rowid LIMIT 1").fetchone()[0]
        index.connection.execute("DELETE FROM rows WHERE chunk_id = ?", (victim,))
        index.connection.commit()
        assert index.physical_count == index.count - 1

    rebuilt = _ensure_for(store)
    with lexical.LexicalIndex.open(rebuilt.path) as index:
        assert index.physical_count == index.count == store.count()
        assert index.connection.execute(
            "SELECT document FROM rows WHERE chunk_id = ?", (victim,)
        ).fetchone() is not None


def test_sparse_target_count_mismatch_rolls_back_before_stamping(store, monkeypatch):
    _add(store, 30)
    stamp = _ensure_for(store)
    victim = _rows(30)[0][0]
    _remote(
        """
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.delete(ids=[sys.argv[3]])
""",
        path_of(store), store.name, victim,
    )
    monkeypatch.setattr(lexical, "DIRECT_DELETE", "DELETE FROM main.rows WHERE 0")
    selection = _selection(store)
    with hybrid._open_catalog(selection) as catalog, lexical.LexicalIndex.open(
        stamp.path, write=True, max_index_bytes=hybrid.MAX_INDEX_BYTES,
    ) as index:
        previous = index.revision
        revision = catalog.revision(str(store.id))
        assert lexical.reconcile(
            index, catalog, lambda: iter(()), hybrid.MAX_CHUNK_BYTES, str(store.id), None,
            expected_revision=revision, direct_verified=True,
        ) == 1
        assert index.revision == previous
        assert index.physical_count == previous[0]
    rebuilt = _ensure_for(store)
    with lexical.LexicalIndex.open(rebuilt.path) as index:
        assert index.physical_count == index.count == store.count()
        assert index.connection.execute(
            "SELECT 1 FROM rows WHERE chunk_id = ?", (victim,)
        ).fetchone() is None


def test_capture_retries_candidate_loss_only_after_a_revision_change(store, monkeypatch):
    _add(store, 20)
    _ensure_for(store)
    selection = _selection(store)
    monkeypatch.setattr(hybrid, "_open_selection", lambda _selection: store)
    options = {"query": "tok1", **LEXICAL_ONLY}
    transient = "Chroma returned incomplete evidence for the captured candidate IDs."
    calls = []
    real_capture = hybrid.capture

    def changed_capture(collection, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            _add(store, 1, start=1000, tag="race")
            raise hybrid._CandidateUnavailable(transient)
        return real_capture(collection, **kwargs)

    monkeypatch.setattr(hybrid, "capture", changed_capture)
    assert hybrid._capture_selection(selection, DEFAULT_EMBEDDING_MODEL, options)
    assert len(calls) == 2


def test_capture_preserves_stable_candidate_errors_and_size_limits(store, monkeypatch):
    _add(store, 20)
    _ensure_for(store)
    selection = _selection(store)
    monkeypatch.setattr(hybrid, "_open_selection", lambda _selection: store)
    options = {"query": "tok1", **LEXICAL_ONLY}
    calls = []

    def stable_capture(_collection, **_kwargs):
        calls.append(1)
        raise hybrid._CandidateUnavailable("Chroma returned incomplete evidence for the captured candidate IDs.")

    monkeypatch.setattr(hybrid, "capture", stable_capture)
    with pytest.raises(hybrid.RetrievalError, match="incomplete evidence"):
        hybrid._capture_selection(selection, DEFAULT_EMBEDDING_MODEL, options)
    assert len(calls) == 1

    calls.clear()

    def size_limited_capture(_collection, **_kwargs):
        calls.append(1)
        raise hybrid.RetrievalError("The Chroma candidates exceed the evidence size limit.")

    monkeypatch.setattr(hybrid, "capture", size_limited_capture)
    with pytest.raises(hybrid.RetrievalError, match="evidence size limit"):
        hybrid._capture_selection(selection, DEFAULT_EMBEDDING_MODEL, options)
    assert len(calls) == 1


def test_mixed_sequence_rows_fall_back_to_full_comparison(store, monkeypatch):
    _add(store, 12)
    stamp = _ensure_for(store)
    with sqlite3.connect(path_of(store) + "/chroma.sqlite3") as database:
        database.execute(
            "UPDATE embeddings SET seq_id = CAST(seq_id AS BLOB) WHERE embedding_id = ?",
            ("row-00000",),
        )
        database.commit()

    # Keep the legacy full source available, but make sparse hydration fail if
    # the mixed sequence shape is incorrectly treated as incremental-safe.
    monkeypatch.setattr(lexical, "DIRECT_INCREMENTAL_PENDING", "SELECT unsupported_sparse_source")
    _add(store, 1, start=1000, tag="mixed")
    updated = _ensure_for(store)
    assert updated.revision[1] > stamp.revision[1]
    with lexical.LexicalIndex.open(updated.path) as index:
        assert index.connection.execute(
            "SELECT document FROM rows WHERE chunk_id = 'row-01000'",
        ).fetchone()[0]


def test_revision_follows_every_mutation_and_ignores_readers(store):
    keys = _add(store, 6)

    def revision():
        with hybrid._open_catalog(_selection(store)) as catalog:
            return catalog.revision(str(store.id))

    seen = [revision()]
    steps = [
        lambda: _add(store, 3, start=100),
        lambda: store.delete(ids=[keys[0]]),
        lambda: store.update(ids=[keys[1]], documents=["alpha revised"], embeddings=[[0.0, 1.0]]),
        lambda: store.update(ids=[keys[1]], metadatas=[{"file_name": "renamed.txt"}]),
        lambda: store.upsert(ids=[keys[2]], documents=["beta upserted"], embeddings=[[0.0, 1.0]],
                             metadatas=[{"file_name": "b.txt"}]),
        lambda: (store.delete(ids=[keys[3]]), _add(store, 1, start=200)),
    ]
    for step in steps:
        step()
        seen.append(revision())
    assert len(set(seen)) == len(seen)
    assert seen[-1][0] == seen[-2][0], "delete and add keep the count, so the watermark must move"
    reader = chromadb.PersistentClient(path=path_of(store), settings=Settings(anonymized_telemetry=False))
    refreshed = reader.get_collection(store.name, embedding_function=None)
    refreshed.get(limit=2, include=["documents"])
    refreshed.query(query_embeddings=[[1.0, 0.0]], n_results=2)
    assert indexed(store, "tok1")
    assert revision() == seen[-1]


def test_restored_older_database_is_reconciled(tmp_path):
    path, name = str(tmp_path / "store"), "synthetic_restore"
    _remote("""
collection = client.create_collection(sys.argv[2], embedding_function=None, metadata={"embedding_model": "fixture"})
collection.add(ids=[f"row-{i:04}" for i in range(60)], documents=[f"passage {i} tok{i % 5}" for i in range(60)],
               embeddings=[[float(i % 3), 1.0] for i in range(60)], metadatas=[{"file_name": f"d{i % 4}.txt"} for i in range(60)])
""", path, name)
    backup = tmp_path / "backup"
    shutil.copytree(path, backup)
    _remote("""
collection = client.get_collection(sys.argv[2], embedding_function=None)
collection.add(ids=[f"late-{i:03}" for i in range(10)], documents=[f"later passage {i}" for i in range(10)],
               embeddings=[[0.0, 1.0]] * 10, metadatas=[{"file_name": "late.txt"}] * 10)
""", path, name)
    assert len(hybrid.search_store(path, name, "later", **LEXICAL_ONLY)) == 5
    shutil.rmtree(path)
    shutil.copytree(backup, path)
    assert hybrid.search_store(path, name, "later", **LEXICAL_ONLY) == []
    assert len(hybrid.search_store(path, name, "tok1", **LEXICAL_ONLY)) == 5


@pytest.mark.skipif(os.name != "nt", reason="the advisory lock probe is Windows-specific")
def test_cold_build_holds_the_store_lock_only_briefly(store):
    _add(store, 4000)
    path, started, done, longest, observed = path_of(store), Event(), Event(), [0.0], [0]
    selection = hybrid.persistent_selection(store)

    def search():
        started.set()
        assert hybrid._search_persistent(selection, "tok1", DEFAULT_EMBEDDING_MODEL, lambda: [1.0, 0.0], dict(OPTIONS))
        done.set()

    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(search)
        assert started.wait(15)
        held_since = None
        while not done.is_set():
            if _probe_lock(path):
                held_since = None
            else:
                observed[0] += 1
                held_since = held_since or time.monotonic()
                longest[0] = max(longest[0], time.monotonic() - held_since)
            time.sleep(0.02)
        task.result(timeout=60)
    assert observed[0] and longest[0] < hybrid.LOCK_SECONDS


def test_corrupt_truncated_and_foreign_indexes_are_rebuilt(store):
    _add(store, 40)
    matches_reference(store, "cold")
    path = index_path(store)
    path.write_bytes(b"this is not a database" * 64)
    matches_reference(store, "corrupt")
    with path.open("r+b") as handle:
        handle.truncate(1024)
    matches_reference(store, "truncated")
    with closing(sqlite3.connect(path)) as database:
        database.execute("PRAGMA user_version = 99")
        database.commit()
    matches_reference(store, "foreign schema version")
    with closing(sqlite3.connect(path)) as database:
        database.execute("DROP TABLE evidence_idx")
        database.commit()
    expected = hybrid.capture(store, "tok1")
    assert hybrid.search_store(path_of(store), store.name, "tok1") == expected
    with lexical.LexicalIndex.open(path) as rebuilt:
        assert rebuilt.connection.execute("SELECT count(*) FROM rows").fetchone()[0] == 40
    assert sorted(path.name for path in index_dir(store).iterdir()) == sorted(["store.json", f"{store.id}.sqlite"])


def test_abandoned_staging_is_pruned_and_publication_survives_a_sharing_violation(store, monkeypatch):
    _add(store, 30)
    assert _ensure_for(store)
    directory = index_dir(store)
    abandoned = directory / f"{store.id}.{os.getpid()}.7.building"
    abandoned.write_bytes(b"abandoned")
    stale = time.time() - 2 * (lexical.BUILD_SECONDS + 60)
    os.utime(abandoned, (stale, stale))
    young = directory / f"{store.id}.{os.getpid()}.8.building"
    young.write_bytes(b"in progress")
    _add(store, 5, start=1000)
    assert _ensure_for(store)
    assert not abandoned.exists() and young.exists()
    young.unlink()

    real, attempts = os.replace, [0]

    def flaky(source, target):
        attempts[0] += 1
        if attempts[0] <= 2:
            raise PermissionError(32, "The process cannot access the file")
        return real(source, target)

    monkeypatch.setattr(lexical.os, "replace", flaky)
    index_path(store).unlink()
    assert _ensure_for(store) and attempts[0] == 3

    def locked(_source, _target):
        raise PermissionError(32, "The process cannot access the file")

    monkeypatch.setattr(lexical.os, "replace", locked)
    index_path(store).unlink()
    with pytest.raises(lexical.LexicalIndexError) as information:
        _ensure_for(store)
    assert information.value.reason == "io"
    assert not list(directory.glob("*.building"))
    monkeypatch.undo()
    assert _ensure_for(store)
    matches_reference(store, "published after the sharing violations", filters=True)


def test_removed_collections_and_stores_lose_their_index(store):
    _add(store, 20)
    assert indexed(store, "tok1") and index_path(store).is_file()
    client = chromadb.PersistentClient(path=path_of(store), settings=Settings(anonymized_telemetry=False))
    second = client.create_collection("synthetic_second", embedding_function=None,
                                      metadata={"embedding_model": DEFAULT_EMBEDDING_MODEL})
    _add(second, 20, start=500)
    assert indexed(second, "tok1") and index_path(second).is_file()
    client.delete_collection(store.name)
    assert indexed(second, "tok1")
    assert not index_path(store).exists() and index_path(second).is_file()
    orphan = index_dir(store).parent / ("f" * 32)
    orphan.mkdir()
    (orphan / "store.json").write_text(json.dumps({"store_path": str(orphan.parent / "gone")}), encoding="utf-8")
    (orphan / "x.sqlite").write_bytes(b"orphan")
    assert indexed(second, "tok1")
    assert not orphan.exists()


def _store_state(root):
    """Everything a reader could add to a store: tables, their rows and files."""
    with closing(sqlite3.connect(f"file:{Path(root) / 'chroma.sqlite3'}?mode=ro", uri=True)) as database:
        tables = [row[0] for row in database.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        rows = {
            table: database.execute(f"SELECT * FROM {table}").fetchall()
            for table in tables if not table.startswith("sqlite_") and table != "acquire_write"
        }
    return tables, rows, sorted(str(path.relative_to(root)) for path in Path(root).rglob("*"))


def test_searches_add_nothing_to_the_store(store):
    _add(store, 25)
    assert indexed(store, "tok1")
    before = _store_state(path_of(store))
    assert indexed(store, "w3") and indexed(store, "tok1", filter_text="doc01")
    assert _store_state(path_of(store)) == before


def test_text_limit_is_raised_where_the_reference_raises_it(store):
    _add(store, 20)
    store.add(ids=["big"], documents=["x" * (600 * 1024)], embeddings=[[0.0, 1.0]], metadatas=[{"file_name": "big.txt"}])
    with pytest.raises(hybrid.RetrievalError, match="text limit"):
        reference(store, "tok1")
    with pytest.raises(hybrid.RetrievalError, match="text limit"):
        indexed(store, "tok1")
    assert indexed(store, "tok1", filter_text="doc0") == reference(store, "tok1", filter_text="doc0")


def test_size_limit_and_build_budget_are_explicit_and_leave_no_staging(store, monkeypatch):
    _add(store, 20)
    assert _ensure_for(store)
    index_path(store).unlink()
    with pytest.raises(lexical.LexicalIndexError) as information:
        _ensure_for(store, max_index_bytes=3 * lexical.PAGE_SIZE)
    assert information.value.reason == "limit" and not index_path(store).exists()

    monkeypatch.setattr(lexical, "PROGRESS_OPS", 1)
    with pytest.raises(lexical.LexicalIndexError) as information:
        _ensure_for(store, build_seconds=0)
    assert information.value.reason == "budget" and not list(index_dir(store).glob("*.building"))
    monkeypatch.undo()
    assert _ensure_for(store)
    matches_reference(store, "after the explicit failures")


def test_duplicate_source_ids_fail_explicitly(tmp_path):
    path = tmp_path / "duplicate.sqlite"
    connection = lexical._connect(path, read_only=False, cache_kib=1024, max_index_bytes=hybrid.MAX_INDEX_BYTES)
    for statement in lexical.TABLE_SQL:
        connection.execute(statement)
    index = lexical.LexicalIndex(path, connection)
    with pytest.raises(lexical.LexicalIndexError) as information:
        lexical._load_paged(index, lambda: iter([("a", "first"), ("a", "second")]), None)
    assert information.value.reason == "duplicate"
    index.close()


def test_busy_catalog_keeps_the_existing_code_and_marks_nothing(store, monkeypatch):
    _add(store, 10)
    assert indexed(store, "tok1")

    def busy(_selection):
        raise lexical.LexicalIndexError("busy")

    monkeypatch.setattr(hybrid, "_open_catalog", busy)
    for attempt in (
        lambda: indexed(store, "tok1"),
        lambda: hybrid.validate_existing_collection(path_of(store), store.name, embedding_model=DEFAULT_EMBEDDING_MODEL),
    ):
        with pytest.raises(hybrid.ChromaAccessError) as information:
            attempt()
        assert information.value.code == "busy"
    assert not (index_dir(store) / "no-catalog").exists()
    assert not (index_dir(store) / "no-direct-read").exists()
    monkeypatch.undo()
    assert indexed(store, "tok1") == reference(store, "tok1")


def test_hydration_guard_rejects_an_index_that_disagrees_with_the_store(store):
    _add(store, 30)
    assert indexed(store, "tok1")
    selected = {row["chunk_id"] for row in indexed(store, "tok1")}
    # The persistent capture window is at least 50, so this 30-row collection
    # hydrates every vector candidate even though only top_k + additional rows
    # are returned.  Tamper a hydrated lower-ranked row, not a final result.
    with closing(sqlite3.connect(index_path(store))) as database:
        victim = database.execute(
            "SELECT chunk_id FROM rows WHERE chunk_id NOT IN (%s) ORDER BY rowid LIMIT 1"
            % ",".join("?" * len(selected)), tuple(selected),
        ).fetchone()[0]
        assert victim not in selected
        database.execute(
            "UPDATE rows SET document = document || ' indexdriftuniqueqz7' WHERE chunk_id = ?",
            (victim,),
        )
        database.commit()
    assert victim not in {row["chunk_id"] for row in reference(store, "tok1")}
    assert indexed(store, "tok1") == reference(store, "tok1")
    assert (index_dir(store) / "no-direct-read").is_file()
    matches_reference(store, "direct reads rejected", exact=True, filters=True)


def test_large_change_rebuilds_and_a_write_during_the_build_is_caught_up(store, monkeypatch):
    _add(store, 60)
    assert _ensure_for(store)
    monkeypatch.setattr(lexical, "REBUILD_ROWS", 2)
    keys, *_ = _rows(4, start=900)
    store.update(ids=keys, documents=[f"changed {key} tok1" for key in keys], embeddings=[[0.5, 0.5]] * 4)
    assert _ensure_for(store)
    assert not list(index_dir(store).glob("*.building"))
    monkeypatch.undo()
    matches_reference(store, "four edits above an in-place bound of two", exact=True, filters=True)

    real_build = lexical._build

    def build_then_write(*args, **kwargs):
        result = real_build(*args, **kwargs)
        _add(store, 6, start=2000, tag="late")
        return result

    monkeypatch.setattr(lexical, "_build", build_then_write)
    index_path(store).unlink()
    assert _ensure_for(store)
    monkeypatch.undo()
    assert indexed(store, "late1", **LEXICAL_ONLY) == reference(store, "late1", **LEXICAL_ONLY)
    assert not list(index_dir(store).glob("*.building"))
    matches_reference(store, "after the caught-up build", exact=True, filters=True)


def test_one_capture_process_per_search_and_native_fallbacks(store, monkeypatch):
    _add(store, 30)
    real, calls = hybrid._run_operation, []

    def counting(operation, selection, **arguments):
        calls.append(operation)
        return real(operation, selection, **arguments)

    monkeypatch.setattr(hybrid, "_run_operation", counting)
    hybrid.validate_existing_collection(path_of(store), store.name, embedding_model=DEFAULT_EMBEDDING_MODEL)
    assert calls == []
    rows = hybrid.search_store(path_of(store), store.name, "tok1", embedding_model=DEFAULT_EMBEDDING_MODEL,
                               embed=lambda: [1.0, 0.0], **OPTIONS)
    assert calls == ["capture"] and rows == reference(store, "tok1")

    def unreadable(_selection):
        raise lexical.LexicalIndexError("layout")

    monkeypatch.setattr(hybrid, "_open_catalog", unreadable)
    calls.clear()
    hybrid.validate_existing_collection(path_of(store), store.name, embedding_model=DEFAULT_EMBEDDING_MODEL)
    assert calls == ["ready"]
    calls.clear()
    rows = hybrid.search_store(path_of(store), store.name, "tok1", embedding_model=DEFAULT_EMBEDDING_MODEL,
                               embed=lambda: [1.0, 0.0], **OPTIONS)
    assert calls == ["inspect", "capture"] and rows == reference(store, "tok1")


def test_requests_without_a_lexical_leg_build_no_index(store):
    _add(store, 20)
    assert hybrid.search_collection(
        store, "tok1", embedding_model=DEFAULT_EMBEDDING_MODEL, embed=lambda: [1.0, 0.0],
        top_k=5, vector_weight=1.0, lexical_weight=0.0,
    )
    hybrid.search_collection(
        store, "!!!", embedding_model=DEFAULT_EMBEDDING_MODEL, embed=lambda: [1.0, 0.0],
        top_k=5, vector_weight=0.0, lexical_weight=1.0,
    )
    assert not index_dir(store).exists()


def test_empty_collection_returns_nothing_on_both_paths(store):
    assert indexed(store, "tok1") == [] == reference(store, "tok1")
    assert hybrid.search_collection(store, "tok1") == []
    assert hybrid.search_collection(store, "tok1", filter_text="doc") == []


def test_errors_and_output_never_contain_indexed_text(store, monkeypatch, capsys):
    secret = "SECRETMARKERqz7"
    _add(store, 10)
    store.add(ids=["secret"], documents=[f"{secret} tok1"], embeddings=[[0.0, 1.0]], metadatas=[{"file_name": "s.txt"}])
    assert indexed(store, secret)
    index_path(store).unlink()
    with pytest.raises(lexical.LexicalIndexError) as information:
        _ensure_for(store, max_index_bytes=3 * lexical.PAGE_SIZE)
    monkeypatch.setattr(lexical, "PROGRESS_OPS", 1)
    with pytest.raises(lexical.LexicalIndexError) as information:
        _ensure_for(store, build_seconds=0)
    for reason in ("limit", "budget", "io", "corrupt", "changed", "oversized", "duplicate", "missing"):
        message = hybrid._lexical_error(lexical.LexicalIndexError(reason), _selection(store))
        assert secret not in str(message)
    monkeypatch.undo()
    captured = capsys.readouterr()
    assert secret not in captured.out and secret not in captured.err
