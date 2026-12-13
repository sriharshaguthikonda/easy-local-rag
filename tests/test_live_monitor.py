import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

import live_monitor as live
from ingest_documents import IngestError


def test_legacy_and_unicode(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    path = root / "old.HTML"
    path.write_text("<html><body>Repeated phrase</body></html>", encoding="utf-8")
    known = {hashlib.sha256(b"Repeated phrase").hexdigest()}
    source, chunks = live.prepare(root, path.name, known)
    assert not chunks
    path.write_text("<p>New \u03bb</p><script>hidden()</script>", encoding="utf-8")
    source, chunks = live.prepare(root, path.name, known)
    assert list(chunks.values()) == ["New \u03bb"]
    with pytest.raises(IngestError):
        live.prepare(root, "../old.HTML", set())


def test_stale_input_never_added(tmp_path):
    path = tmp_path / "report.txt"
    path.write_text("Unique test evidence")
    source, chunks = live.prepare(tmp_path, path.name, set())
    path.write_text("Modified")
    with pytest.raises(IngestError):
        live.publish({}, lambda text: [0.1], 1, {k: (v, source) for k, v in chunks.items()})


def test_retry_batch_and_idempotent_restart(tmp_path, monkeypatch):
    path = tmp_path / "notes.md"
    path.write_text("First version")
    source, chunks = live.prepare(tmp_path, path.name, set())
    store = {}
    batch = {k: (v, source) for k, v in chunks.items()}
    def writer(selection, model, ids, values=None):
        missing = [k for k in ids if k not in store]
        if values:
            store.update(zip(ids, values["documents"]))
        return missing
    monkeypatch.setattr(live, "watcher_chunks", writer)
    with pytest.raises(IngestError):
        live.publish({}, lambda text: [0.1], 2, batch)
    assert not store
    assert live.publish({}, lambda text: [0.1], 1, batch) == 1
    assert live.publish({}, lambda text: [0.1], 1, batch) == 0
    assert len(store) == 1
    monkeypatch.setattr(live, "watcher_chunks", lambda *args: list(batch))
    with pytest.raises(IngestError):
        live.publish({}, lambda text: [0.1], 1, batch)


def test_offline_and_linked_files_are_rejected():
    for flag in (0x400, 0x1000, 0x40000, 0x400000):
        assert live.unavailable(SimpleNamespace(st_file_attributes=flag))


def test_monitor_launcher_anchors_paths():
    script = Path(__file__).parents[1] / "Monitor_changes_for_chromadb_groq_chat.bat"
    value = script.read_text().lower()
    assert "%~dp0" in value and ".venv" in value and "--live-sync" in value
    assert "cd c:" not in value and "easyrag/" not in value


def test_real_watcher_restart_and_incremental_changes(tmp_path, monkeypatch):
    import sqlite3
    import subprocess
    import sys
    from docx import Document
    from contextlib import closing

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "state"))
    store, root = tmp_path / "store", tmp_path / "source"
    root.mkdir()
    subprocess.run([sys.executable, "-c", """
import sys
import chromadb
from chromadb.config import Settings
client = chromadb.PersistentClient(path=sys.argv[1], settings=Settings(anonymized_telemetry=False))
c = client.create_collection(sys.argv[2], embedding_function=None, metadata={
    'embedding_model': sys.argv[3], 'embedding_model_digest': 'a'*64})
c.add(ids=['legacy'], documents=['old'], embeddings=[[1.0, 0.0]])
""", str(store), live.COLLECTION, live.MODEL], check=True, timeout=90)
    for ext in ("txt", "md", "html", "pdf"):
        (root / ("sample." + ext)).write_text("unique " + ext)
    (root / "copy.txt").write_text("unique txt")
    doc = Document()
    doc.add_paragraph("unique docx")
    doc.save(root / "sample.docx")

    class LocalEmbedding:
        def __init__(self, model, expected_digest):
            assert model == live.MODEL and expected_digest == "a" * 64

        def __call__(self, text):
            return [0.0, 1.0]

        def close(self):
            pass

    monkeypatch.setattr(live, "_OllamaEmbedder", LocalEmbedding)
    import os
    def age():
        for file in root.iterdir():
            os.utime(file, (1000, 1000))
    age()
    with closing(sqlite3.connect(tmp_path / "progress.db")) as db:
        db.execute("CREATE TABLE processed (key TEXT PRIMARY KEY, size INTEGER, mtime INTEGER)")
        for expected in (4, 0, 1):
            if expected == 1:
                (root / "copy.txt").write_text("distinct revision")
                (root / "sample.md").unlink()
                age()
            state = dict(added=0, checked=0)
            live.scan_once(root, *live.enrolled(store), db, state, lambda: None, tmp_path / "stop")
            assert state["pending"] == 0
            assert state["added"] == expected
    ids = live.enrolled(store)[-1]
    assert len(ids) == 6 and "legacy" in ids
    assert live.digest("unique md") in ids and live.digest("distinct revision") in ids


def test_skip_excluded_trees_before_scandir(tmp_path, monkeypatch):
    import drive_scan
    root = tmp_path / "source"
    root.mkdir()
    denied = ["node_modules", "temp", "credentials", "build", "__pycache__"]
    for name in denied:
        (root / name).mkdir()
    (root / "report.txt").write_text("example")
    original = drive_scan.os.scandir

    def checked(path):
        assert Path(path).name not in denied
        return original(path)

    monkeypatch.setattr(drive_scan.os, "scandir", checked)
    assert [name for name, _, _ in drive_scan.iter_files(root)] == ["report.txt"]


def test_hidden_or_temporary_files_fail_revalidation():
    for flag in (0x2, 0x100):
        assert live.unavailable(SimpleNamespace(st_file_attributes=flag))


def test_isolate_invalid_html_and_stale_files(tmp_path, monkeypatch):
    import os
    import sqlite3
    from contextlib import closing

    for name in ("bad.html", "stale.txt", "valid.txt"):
        (tmp_path / name).write_text(name)
        os.utime(tmp_path / name, (1000, 1000))
    prepare = live.prepare

    def parse(root, relative, known):
        if relative == "bad.html":
            raise ValueError("private content")
        return prepare(root, relative, known)

    def check(source):
        if source.relative_path == "stale.txt":
            raise IngestError("source_changed")

    monkeypatch.setattr(live, "prepare", parse)
    monkeypatch.setattr(live.docs, "verify_source", check)
    monkeypatch.setattr(live, "_OllamaEmbedder", lambda *a, **k: SimpleNamespace(close=lambda: None))
    accepted = []

    def write(selection, embed, dimension, group):
        for text, source in group.values():
            check(source)
            accepted.append(text)
        return len(group)

    monkeypatch.setattr(live, "publish", write)
    state = dict(added=1, checked=0)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE processed (key TEXT PRIMARY KEY, size INTEGER, mtime INTEGER)")
        live.scan_once(tmp_path, {}, "digest", 2, set(), db, state, lambda: None, tmp_path / "stop")
        assert db.execute("SELECT COUNT(*) FROM processed").fetchone()[0] == 1
    assert accepted == ["valid.txt"]
    assert state["pending"] == 2 and "private content" not in str(state)


@pytest.mark.parametrize("bad_pin", [b"{", b"null"])
def test_corrupt_enrollment_stops_without_retry(tmp_path, monkeypatch, bad_pin):
    import json
    source = tmp_path / "root"
    source.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    (state / "enrolled.json").write_bytes(bad_pin)
    monkeypatch.setattr(live, "enrolled", lambda *a: pytest.fail("opened a store before validating enrollment"))
    assert live.run(source, tmp_path / "store", state) == 2
    assert json.loads((state / "health.json").read_bytes())["phase"] == "blocked"


def test_permanent_embedding_mismatch_stops(tmp_path, monkeypatch):
    import json
    source = tmp_path / "root"
    source.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    (state / "enrolled.json").write_text('{"dimension": 2}')

    def reject(*a):
        raise IngestError("embedding_model_changed")

    monkeypatch.setattr(live, "enrolled", reject)
    monkeypatch.setattr(live.time, "sleep", lambda n: pytest.fail("retrying permanent mismatch"))
    assert live.run(source, tmp_path / "store", state) == 2
    assert json.loads((state / "health.json").read_bytes())["reason"] == "embedding_model_changed"


def test_dense_text_fits_embedding_window(tmp_path):
    # Dense punctuation can tokenize to nearly one token per character.
    content = ".*#_!?" * 145
    (tmp_path / "dense.md").write_text(content)
    _, chunks = live.prepare(tmp_path, "dense.md", set())
    assert max(map(len, chunks.values())) <= 450
    assert "".join(chunks.values()) == content


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
@pytest.mark.parametrize("ext", ["md", "txt", "htm"])
def test_utf16_bom_preserves_source_identity_and_unicode(tmp_path, ext, encoding):
    content = "caf\u00e9 \u03bb"
    text = "<p>" + content + "</p>" if ext == "htm" else content
    path = tmp_path / ("sample." + ext)
    raw = ("\ufeff" + text).encode(encoding)
    path.write_bytes(raw)
    source, chunks = live.prepare(tmp_path, path.name, set())
    assert source.raw_sha256 == hashlib.sha256(raw).hexdigest()
    assert list(chunks.values()) == [content]
    live.verify(source)


def test_reject_broken_utf16_and_utf32(tmp_path):
    path = tmp_path / "bad.txt"
    for value in (b"\xff\xfe\x00", "bad".encode("utf-32")):
        path.write_bytes(value)
        with pytest.raises(IngestError):
            live.prepare(tmp_path, path.name, set())


def test_unchanged_invalid_files_are_deferred_until_revised(tmp_path, monkeypatch):
    from contextlib import closing
    import os
    import sqlite3
    file = tmp_path / "empty.html"
    file.write_text("<p></p>")
    os.utime(file, (1000, 1000))
    cache = {}
    calls = []

    def fail(root, name, known):
        calls.append(name)
        raise IngestError("empty_or_binary")

    monkeypatch.setattr(live, "prepare", fail)
    state = dict(checked=0, added=0)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE processed (key TEXT PRIMARY KEY, size INTEGER, mtime INTEGER)")
        for index in range(3):
            if index == 2:
                os.utime(file, (1020, 1020))
            live.scan_once(tmp_path, {}, "", 1, set(), db, state, lambda: None, tmp_path / "stop", cache)
            assert state["pending"] == state["invalid"] == 1
            assert state["reasons"] == {"empty_or_binary": 1}
    assert calls == [file.name, file.name]


def test_recheck_does_not_start_native_process(tmp_path, monkeypatch):
    import contextlib
    selection = dict(name="name", expected_id="approved", tenant="tenant", database="database")

    def deny(*args):
        pytest.fail("opened a new native reader on the idle path")

    catalog = SimpleNamespace(collection_id=lambda *args: "replaced")
    monkeypatch.setattr(live.hybrid, "open_existing_collection", deny)
    monkeypatch.setattr(live.hybrid, "store_lock", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(live.hybrid, "_open_catalog", lambda *a: contextlib.nullcontext(catalog))
    with pytest.raises(IngestError, match="enrollment_changed"):
        live.enrolled(tmp_path, selection=selection)


def test_invalid_mode_cannot_start_legacy_writer(monkeypatch):
    import monitor_file_changes_update_chromaDB as entry
    monkeypatch.setattr(entry, "main", lambda: pytest.fail("started a writer"))
    assert entry.cli(["--live-snyc"]) == 2
    assert entry.cli(["--live-sync", "--enroll-monitor"]) == 2
