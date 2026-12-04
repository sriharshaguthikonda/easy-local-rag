import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODEL = "mxbai-embed-large"


@pytest.fixture(autouse=True)
def local_application_state(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "state"))


def _native_rows(store):
    from chroma_hybrid_retrieval import open_existing_collection

    selection = open_existing_collection(store, "fixture")
    return selection.get(limit=100, include=["documents", "metadatas"])


def _run_cli(tmp_path, *args):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("GROQ_", "OLLAMA_", "OPENAI_"))
    }
    env.update(
        LOCALAPPDATA=str(tmp_path / "state"),
        PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH")))),
        PYTHONIOENCODING="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "chroma_ingest.py"), *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )


def _create_labelled_store(path, collection="fixture", *, seed_legacy=False):
    script = """
import sys
import chromadb
from chromadb.config import Settings

path, name, model, seed_legacy = sys.argv[1:]
client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
client.create_collection(name, embedding_function=None, metadata={"embedding_model": model})
if seed_legacy == "1":
    client.get_collection(name, embedding_function=None).add(
        ids=["legacy-id"], documents=["legacy fixture"], embeddings=[[1.0, 0.0]],
        metadatas=[{"file_name": "legacy.txt", "modification_time": 1.0}],
    )
"""
    subprocess.run(
        [sys.executable, "-c", script, str(path), collection, MODEL, "1" if seed_legacy else "0"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        timeout=90,
    )


def _lexical_parity(store, query):
    from chroma_hybrid_retrieval import search_store

    # Match the #90 oracle's process isolation. An in-process native reader
    # can hold stale Rust Chroma state after a separate writer has committed.
    oracle = """
import json, sys
import chromadb
from chromadb.config import Settings
from chroma_hybrid_retrieval import capture
client = chromadb.PersistentClient(path=sys.argv[1], settings=Settings(anonymized_telemetry=False))
target = client.get_collection("fixture", embedding_function=None)
print(json.dumps(capture(target, sys.argv[2], top_k=5, diversity=0)))
"""
    result = subprocess.run(
        [sys.executable, "-c", oracle, str(store), query],
        cwd=ROOT, capture_output=True, encoding="utf-8", check=True, timeout=90,
    )
    expected = json.loads(result.stdout)
    indexed = search_store(store, "fixture", query, top_k=5, diversity=0)
    assert indexed == expected
    return indexed


def _json_stdout(result):
    assert result.stdout.strip(), result.stderr
    return json.loads(result.stdout)


def test_scan_and_dry_run_cli_are_json_and_provider_free(tmp_path):
    root = tmp_path / "sources"
    root.mkdir()
    (root / "a.txt").write_text("alpha fixture", encoding="utf-8")
    (root / "b.html").write_text("<p>beta fixture</p>", encoding="utf-8")
    (root / "ignored.bin").write_bytes(b"not an input")
    store = tmp_path / "chroma"
    _create_labelled_store(store)

    scanned = _run_cli(tmp_path, "scan", root)
    assert scanned.returncode == 0, scanned.stdout + scanned.stderr
    scan_result = _json_stdout(scanned)
    assert scan_result["files"] == 2
    assert scan_result["errors"] == 0

    dry_run = _run_cli(
        tmp_path,
        "sync",
        root,
        "--store",
        store,
        "--collection",
        "fixture",
        "--embedding-model",
        MODEL,
        "--dry-run",
    )
    assert dry_run.returncode == 0, dry_run.stdout + dry_run.stderr
    dry_result = _json_stdout(dry_run)
    assert dry_result["added"] >= 2
    assert dry_result["errors"] == 0

    assert _native_rows(store)["ids"] == []


def test_cli_does_not_echo_invalid_input_or_arguments(tmp_path):
    root = tmp_path / "sources"
    root.mkdir()
    (root / "broken.pdf").write_bytes(b"private-fixture-content-that-is-not-a-pdf")

    scanned = _run_cli(tmp_path, "scan", root)
    assert _json_stdout(scanned)["errors"] == 1
    invalid = _run_cli(tmp_path, "scan", root, "--private-fixture-argument")
    assert invalid.returncode == 2
    assert _json_stdout(invalid) == {"error": "invalid_argument"}
    assert "private-fixture" not in scanned.stdout + scanned.stderr + invalid.stdout + invalid.stderr


def test_sync_noop_and_update_refresh_native_lexical_results(tmp_path):
    from chroma_hybrid_retrieval import _ensure_lexical, _read_selection, search_store
    from chroma_ingest import sync
    from chroma_ingest_native import _valid_row

    root = tmp_path / "sources"
    root.mkdir()
    source = root / "article.txt"
    source.write_text("original-only-token", encoding="utf-8")
    # Chroma 1.5.9 rounds this epoch float by one ULP on metadata readback.
    timestamp = 1_785_913_389_098_280_700
    os.utime(source, ns=(timestamp, timestamp))
    store = tmp_path / "chroma"
    _create_labelled_store(store)

    embedded = []

    def embed(text):
        embedded.append(text)
        return [1.0, 0.0]

    first = sync(root, store, "fixture", MODEL, embed=embed)
    assert first["added"] >= 1
    assert embedded
    row = _native_rows(store)
    identifier, metadata = row["ids"][0], dict(row["metadatas"][0])
    assert _valid_row(identifier, metadata, metadata["elrag_root"], metadata["elrag_source"])
    metadata["elrag_chunk_count"] = 2
    assert not _valid_row(identifier, metadata, metadata["elrag_root"], metadata["elrag_source"])
    assert _lexical_parity(store, "original-only-token")
    embedded.clear()
    selection = _read_selection(store, "fixture")
    warmed = _ensure_lexical(selection)
    assert warmed is not None
    cache_info = warmed.path.stat()
    os.utime(source, (source.stat().st_atime, source.stat().st_mtime + 10))

    def unexpected_embed(_text):
        raise AssertionError("unchanged sources must not be embedded")

    second = sync(root, store, "fixture", MODEL, embed=unexpected_embed)
    assert second["unchanged"] >= 1
    assert not embedded
    same = _ensure_lexical(selection)
    assert same.revision == warmed.revision
    assert same.path.stat().st_ino == cache_info.st_ino
    assert same.path.stat().st_mtime_ns == cache_info.st_mtime_ns

    source.write_text("updated-only-token", encoding="utf-8")
    replaced = sync(root, store, "fixture", MODEL, embed=embed)
    assert replaced["replaced"] >= 1

    rows = _lexical_parity(store, "updated-only-token")
    assert any("updated-only-token" in row["document"] for row in rows)
    old_rows = search_store(
        store,
        "fixture",
        "original-only-token",
        vector_weight=0,
        lexical_weight=1,
        top_k=5,
    )
    assert not any("original-only-token" in row["document"] for row in old_rows)


def test_sync_renames_owned_source_but_keeps_same_hash_copy_independent(tmp_path):
    from chroma_ingest import sync

    root = tmp_path / "sources"
    root.mkdir()
    original = root / "original.txt"
    original.write_text("same-content-token", encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)

    sync(root, store, "fixture", MODEL, embed=lambda _text: [1.0, 0.0])
    original_rows = _native_rows(store)
    original_ids = set(original_rows["ids"])

    renamed = root / "renamed.txt"
    original.rename(renamed)
    rename_result = sync(root, store, "fixture", MODEL, embed=lambda _text: [1.0, 0.0])
    assert rename_result["renamed"] >= 1
    renamed_rows = _native_rows(store)
    assert set(renamed_rows["ids"]) == original_ids
    assert {meta["file_name"] for meta in renamed_rows["metadatas"]} == {str(renamed.resolve())}
    assert _lexical_parity(store, "same-content-token")

    shutil.copyfile(renamed, root / "copy.txt")
    copy_result = sync(root, store, "fixture", MODEL, embed=lambda _text: [1.0, 0.0])
    assert copy_result["added"] >= 1
    copied_rows = _native_rows(store)
    assert {meta["file_name"] for meta in copied_rows["metadatas"]} == {
        str(renamed.resolve()), str((root / "copy.txt").resolve())
    }
    assert len(copied_rows["ids"]) > len(original_ids)
    assert _lexical_parity(store, "same-content-token")

    original.write_text("new occupant of the previous path", encoding="utf-8")
    preview = sync(root, store, "fixture", MODEL, dry_run=True)
    assert (preview["unchanged"], preview["added"]) == (2, 1)
    assert set(_native_rows(store)["ids"]) == set(copied_rows["ids"])
    assert sync(root, store, "fixture", MODEL, embed=lambda _: [1.0, 0.0]) == preview
    final = _native_rows(store)
    assert {identifier for identifier, meta in zip(final["ids"], final["metadatas"])
            if meta["file_name"] == str(renamed.resolve())} == original_ids


def test_competing_source_write_rejects_stale_preflight(tmp_path, monkeypatch):
    import chroma_ingest
    from chroma_ingest_state import is_pending

    root = tmp_path / "sources"
    root.mkdir()
    source = root / "article.txt"
    source.write_text("first synthetic plan", encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)
    native = chroma_ingest._run_operation

    def race(operation, selection, **arguments):
        if operation == "ingest_apply":
            source.write_text("competing committed version", encoding="utf-8")
            with monkeypatch.context() as inner:
                inner.setattr(chroma_ingest, "_run_operation", native)
                result = chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [1.0, 0.0])
                assert result["added"] == 1
        return native(operation, selection, **arguments)

    with monkeypatch.context() as outer:
        outer.setattr(chroma_ingest, "_run_operation", race)
        with pytest.raises(chroma_ingest.IngestError, match="changed"):
            chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    assert not is_pending(store, tmp_path / "state")
    assert _native_rows(store)["documents"] == ["competing committed version"]


def test_deleted_source_reappearing_before_prune_is_retained(tmp_path, monkeypatch):
    import chroma_ingest
    from chroma_ingest_state import is_pending

    root = tmp_path / "sources"
    root.mkdir()
    source = root / "article.txt"
    source.write_text("owned source fixture", encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)
    chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    before = _native_rows(store)

    source.unlink()
    native = chroma_ingest._run_operation
    fired = False

    def race(operation, selection, **arguments):
        nonlocal fired
        if operation == "ingest_apply" and not fired:
            fired = True
            source.write_text("owned source fixture", encoding="utf-8")
        return native(operation, selection, **arguments)

    with monkeypatch.context() as fault:
        fault.setattr(chroma_ingest, "_run_operation", race)
        result = chroma_ingest.sync(root, store, "fixture", MODEL, prune=True)

    assert (result["retained"], result["pruned"]) == (1, 0)

    assert fired
    assert not is_pending(store, tmp_path / "state")
    after = _native_rows(store)
    assert set(after["ids"]) == set(before["ids"])
    assert after["documents"] == before["documents"]


def test_source_changed_before_native_apply_keeps_healthy_snapshot(tmp_path, monkeypatch):
    import chroma_ingest
    from chroma_ingest_state import is_pending

    root = tmp_path / "sources"
    root.mkdir()
    source = root / "article.txt"
    source.write_text("healthy previous snapshot", encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)
    chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    before = _native_rows(store)
    original_stat = source.stat()
    source.write_text("updated previous snapshot", encoding="utf-8")
    os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    native = chroma_ingest._run_operation
    fired = False

    def race(operation, selection, **arguments):
        nonlocal fired
        if operation == "ingest_apply" and not fired:
            fired = True
            source.write_text("mutated previous snapshot", encoding="utf-8")
            os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        return native(operation, selection, **arguments)

    with monkeypatch.context() as fault:
        fault.setattr(chroma_ingest, "_run_operation", race)
        with pytest.raises(chroma_ingest.IngestError, match="changed") as error:
            chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    assert error.value.code == "source_changed"
    assert fired
    assert not is_pending(store, tmp_path / "state")
    after = _native_rows(store)
    assert set(after["ids"]) == set(before["ids"])
    assert after["documents"] == before["documents"]


def test_rename_old_source_reappearing_before_native_apply_falls_back_to_add(
    tmp_path, monkeypatch,
):
    import chroma_ingest
    from chroma_ingest_state import is_pending

    root = tmp_path / "sources"
    root.mkdir()
    original = root / "original.txt"
    original.write_text("rename race fixture", encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)
    chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    before = _native_rows(store)
    original_ids = set(before["ids"])

    renamed = root / "renamed.txt"
    original.rename(renamed)
    native = chroma_ingest._run_operation
    fired = False

    def race(operation, selection, **arguments):
        nonlocal fired
        if operation == "ingest_apply" and not fired:
            fired = True
            original.write_text("reappeared old path", encoding="utf-8")
        return native(operation, selection, **arguments)

    with monkeypatch.context() as fault:
        fault.setattr(chroma_ingest, "_run_operation", race)
        result = chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])

    assert fired
    assert result["renamed"] == 0
    assert result["added"] == 1
    assert result["retained"] == 1
    assert not is_pending(store, tmp_path / "state")
    after = _native_rows(store)
    assert original_ids <= set(after["ids"])
    assert {meta["file_name"] for meta in after["metadatas"]} == {
        str(original.resolve()), str(renamed.resolve()),
    }


def test_interrupted_supersession_fences_and_replays_without_source(tmp_path, monkeypatch):
    import chroma_ingest
    from chroma_hybrid_retrieval import ChromaAccessError, open_existing_collection, search_store
    from chroma_ingest_state import is_pending

    store = tmp_path / "chroma"
    root = tmp_path / "sources"
    root.mkdir()
    source = root / "article.txt"
    source.write_text("older replay fixture", encoding="utf-8")
    _create_labelled_store(store)
    chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    handle = open_existing_collection(store, "fixture")
    source.write_text("newer replay fixture", encoding="utf-8")

    real_run = chroma_ingest._run_operation

    def interrupted(operation, selection, **arguments):
        if operation != "ingest_apply":
            return real_run(operation, selection, **arguments)
        script = """
import json, os, sys
from chromadb.api.models.Collection import Collection
from chroma_ingest_native import native_operation

def exit_before_delete(*args, **kwargs):
    os._exit(73)

Collection.delete = exit_before_delete
payload = json.load(sys.stdin)
native_operation("ingest_apply", payload.pop("selection"), **payload)
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT, capture_output=True, encoding="utf-8", timeout=90,
            input=json.dumps({"selection": selection, **arguments}),
        )
        assert completed.returncode == 73, completed.stderr
        raise ChromaAccessError("unavailable_store")

    with monkeypatch.context() as fault:
        fault.setattr(chroma_ingest, "_run_operation", interrupted)
        try:
            result = chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
        except (ChromaAccessError, chroma_ingest.IngestError):
            pass
        else:
            assert result["errors"]

    assert is_pending(store, tmp_path / "state")
    with pytest.raises(ChromaAccessError, match="recover") as error:
        handle.count()
    assert error.value.code == "recovery_pending"
    with pytest.raises(ChromaAccessError) as error:
        search_store(store, "fixture", "fixture", vector_weight=0, lexical_weight=1, top_k=2)
    assert error.value.code == "recovery_pending"

    source.unlink()
    recovered = _run_cli(tmp_path, "recover", "--store", store)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert _json_stdout(recovered) == {"recovered": True}
    assert not is_pending(store, tmp_path / "state")
    assert _native_rows(store)["documents"] == ["newer replay fixture"]
    second_recovery = _run_cli(tmp_path, "recover", "--store", store)
    assert second_recovery.returncode == 0, second_recovery.stdout + second_recovery.stderr
    assert _json_stdout(second_recovery) == {"recovered": False}


def test_recovery_refuses_same_name_recreated_collection(tmp_path, monkeypatch):
    import chroma_ingest
    from chroma_hybrid_retrieval import state_root
    from chroma_ingest_state import is_pending, save

    root = tmp_path / "sources"
    root.mkdir()
    (root / "article.txt").write_text("synthetic original input", encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)
    native = chroma_ingest._run_operation

    def interrupt(operation, selection, **arguments):
        if operation == "ingest_apply":
            save(store, state_root(), arguments["payload"])
            raise chroma_ingest.IngestError("synthetic_crash")
        return native(operation, selection, **arguments)

    with monkeypatch.context() as fault:
        fault.setattr(chroma_ingest, "_run_operation", interrupt)
        with pytest.raises(chroma_ingest.IngestError, match="synthetic_crash"):
            chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])

    script = """
import sys
import chromadb
from chromadb.config import Settings

path, model, action = sys.argv[1:]
client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
if action == "replace":
    client.delete_collection("fixture")
    replacement = client.create_collection(
        "fixture", metadata={"embedding_model": model}, embedding_function=None,
    )
    replacement.add(ids=["replacement"], embeddings=[[1.0, 0.0]], documents=["replacement fixture"])
else:
    replacement = client.get_collection("fixture", embedding_function=None)
    rows = replacement.get(include=["documents"])
    assert rows["ids"] == ["replacement"] and rows["documents"] == ["replacement fixture"]
"""
    command = [sys.executable, "-c", script, str(store), MODEL]
    subprocess.run([*command, "replace"], check=True, capture_output=True, timeout=90)
    with pytest.raises(chroma_ingest.IngestError, match="changed"):
        chroma_ingest.recover(store)
    assert is_pending(store, state_root())
    subprocess.run([*command, "check"], check=True, capture_output=True, timeout=90)


def test_source_changed_during_embedding_keeps_healthy_snapshot(tmp_path):
    from chroma_ingest import IngestError, sync

    store = tmp_path / "chroma"
    root = tmp_path / "sources"
    root.mkdir()
    source = root / "article.txt"
    source.write_text("healthy previous snapshot", encoding="utf-8")
    _create_labelled_store(store)
    sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    source.write_text("candidate snapshot", encoding="utf-8")

    def mutate(_):
        before = source.stat()
        source.write_text("different snapshot", encoding="utf-8")
        os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
        return [0.0, 1.0]

    try:
        result = sync(root, store, "fixture", MODEL, embed=mutate, prune=True)
    except IngestError as error:
        assert error.code == "source_changed"
    else:
        assert result["errors"] == 1
        assert result["replaced"] == 0
    assert _native_rows(store)["documents"] == ["healthy previous snapshot"]
    assert _lexical_parity(store, "healthy previous snapshot")


def test_empty_root_prunes_only_owned_rows_and_respects_scope(tmp_path):
    from chroma_ingest import sync

    store = tmp_path / "chroma"
    root = tmp_path / "sources"
    root.mkdir()
    source = root / "article.txt"
    source.write_text("owned source fixture", encoding="utf-8")
    _create_labelled_store(store, seed_legacy=True)
    sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    before = _native_rows(store)
    assert len(before["ids"]) == 2

    source.unlink()
    assert sync(root, store, "fixture", MODEL)["pruned"] == 0
    assert sync(root, store, "fixture", MODEL, excludes=("article.txt",), prune=True)["pruned"] == 0
    assert set(_native_rows(store)["ids"]) == set(before["ids"])
    assert sync(root, store, "fixture", MODEL, prune=True)["pruned"] == 1
    rows = _native_rows(store)
    assert rows["ids"] == ["legacy-id"]
    assert rows["documents"] == ["legacy fixture"]
    assert _lexical_parity(store, "fixture")


def test_incomplete_inventory_never_authorizes_prune(tmp_path):
    from chroma_ingest import sync
    from ingest_documents import MAX_SOURCE_BYTES

    root = tmp_path / "sources"
    root.mkdir()
    source = root / "article.txt"
    source.write_text("retained missing document", encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)
    sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])

    source.unlink()
    with (root / "oversize.txt").open("wb") as output:
        output.truncate(MAX_SOURCE_BYTES + 1)
    preview = sync(root, store, "fixture", MODEL, dry_run=True, prune=True)
    assert (preview["errors"], preview["retained"], preview["pruned"]) == (1, 1, 0)
    assert sync(root, store, "fixture", MODEL, prune=True) == preview
    assert _native_rows(store)["documents"] == ["retained missing document"]


def test_replaced_root_never_authorizes_prune(tmp_path, monkeypatch):
    import chroma_ingest

    root = tmp_path / "sources"
    root.mkdir()
    source = root / "article.txt"
    source.write_text("fixture belonging to the previous root", encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)
    chroma_ingest.sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    source.unlink()
    native = chroma_ingest._run_operation

    def replace_root(operation, selection, **arguments):
        if operation == "ingest_inventory":
            root.rename(tmp_path / "previous-root")
            root.mkdir()
        return native(operation, selection, **arguments)

    with monkeypatch.context() as fault:
        fault.setattr(chroma_ingest, "_run_operation", replace_root)
        result = chroma_ingest.sync(root, store, "fixture", MODEL, prune=True)
    assert (result["retained"], result["pruned"]) == (1, 0)
    assert _native_rows(store)["documents"] == ["fixture belonging to the previous root"]


def test_ambiguous_moves_keep_independent_ownership(tmp_path):
    from chroma_ingest import sync

    root = tmp_path / "sources"
    root.mkdir()
    former = root / "article.txt"
    former.write_text("shared-ambiguous-fixture", encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)
    sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    original_id, = _native_rows(store)["ids"]

    shutil.copyfile(former, root / "first.txt")
    former.rename(root / "second.txt")
    result = sync(root, store, "fixture", MODEL, embed=lambda _: [0.0, 1.0])
    assert (result["added"], result["renamed"], result["retained"]) == (2, 0, 1)
    rows = _native_rows(store)
    assert len(set(rows["ids"])) == 3 and original_id in rows["ids"]
    assert _lexical_parity(store, "shared-ambiguous-fixture")


def test_incomplete_previous_source_still_counts_toward_rename_ambiguity(tmp_path):
    from chroma_ingest import _rename_pairs
    from ingest_documents import scan_sources

    (tmp_path / "new.txt").write_text("Synthetic identical source.", encoding="utf-8")
    inventory = scan_sources(tmp_path)
    source, = inventory.sources

    def stored(path, count):
        return [{"metadata": {
            "elrag_path": path,
            "elrag_sha256": source.raw_sha256,
            "elrag_parser": source.parser_stamp,
            "elrag_splitter": source.splitter_stamp,
            "elrag_chunk_count": count,
            "elrag_ordinal": 0,
        }}]

    complete = {"old": stored("old.txt", 1)}
    ambiguous = {**complete, "incomplete": stored("incomplete.txt", 2)}
    ids = {"new.txt": "new"}
    assert _rename_pairs(inventory, [source], ids, complete, (), ()) == {"new": "old"}
    assert _rename_pairs(inventory, [source], ids, ambiguous, (), ()) == {}


def test_sync_repairs_a_missing_trailing_chunk(tmp_path):
    from chroma_ingest import sync

    root = tmp_path / "sources"
    root.mkdir()
    (root / "article.txt").write_text("Synthetic multichunk source. " * 120, encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)
    embed = lambda _: [0.0, 1.0]
    sync(root, store, "fixture", MODEL, embed=embed)
    before = _native_rows(store)
    assert len(before["ids"]) > 1
    _, last_id = max(zip(
        (row["elrag_ordinal"] for row in before["metadatas"]), before["ids"], strict=True,
    ))
    script = """
import sys
import chromadb
from chromadb.config import Settings
client = chromadb.PersistentClient(path=sys.argv[1], settings=Settings(anonymized_telemetry=False))
client.get_collection("fixture", embedding_function=None).delete(ids=[sys.argv[2]])
"""
    subprocess.run(
        [sys.executable, "-c", script, str(store), last_id], check=True, capture_output=True, timeout=90,
    )
    assert set(_native_rows(store)["ids"]) == set(before["ids"]) - {last_id}
    assert sync(root, store, "fixture", MODEL, dry_run=True)["replaced"] == 1
    assert sync(root, store, "fixture", MODEL, embed=embed)["replaced"] == 1
    assert set(_native_rows(store)["ids"]) == set(before["ids"])


def _fake_ollama(monkeypatch, tag, *, redirect=False):
    import httpx

    real_client = httpx.Client
    requests = []

    def handle(request):
        requests.append((request.url.path, request.content))
        assert request.url.host == "127.0.0.1"
        assert request.url.port == 11434
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [tag]})
        assert request.url.path == "/api/embeddings"
        if redirect:
            return httpx.Response(302, headers={"Location": "https://example.invalid/"})
        return httpx.Response(200, json={"embedding": [1, 0]})

    def client(**options):
        assert options["trust_env"] is False
        assert options["follow_redirects"] is False
        return real_client(transport=httpx.MockTransport(handle), **options)

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("OLLAMA_HOST", "https://example.invalid/")
    monkeypatch.setattr(httpx, "Client", client)
    return requests


@pytest.mark.parametrize(
    ("tag_fields", "code"),
    [
        ({"remote_host": "http://127.0.0.1:12345"}, "remote_provider"),
        ({"remote_model": "upstream"}, "remote_provider"),
        ({"size": 0}, "embedding_model_unavailable"),
    ],
)
def test_ollama_rejects_nonlocal_or_uninstalled_tags_before_text(monkeypatch, tag_fields, code):
    from chroma_ingest import IngestError, _OllamaEmbedder

    requests = _fake_ollama(monkeypatch, {"name": MODEL + ":latest", "digest": "a" * 64, "size": 100, **tag_fields})
    with pytest.raises(IngestError) as error:
        _OllamaEmbedder(MODEL)
    assert error.value.code == code
    assert requests == [("/api/tags", b"")]


@pytest.mark.parametrize("redirect", [False, True])
def test_ollama_uses_the_maintained_endpoint_without_redirects(monkeypatch, redirect):
    from chroma_ingest import IngestError, _OllamaEmbedder

    requests = _fake_ollama(
        monkeypatch, {"name": MODEL + ":latest", "digest": "a" * 64, "size": 100}, redirect=redirect,
    )
    embed = _OllamaEmbedder(MODEL)
    try:
        if redirect:
            with pytest.raises(IngestError) as error:
                embed("synthetic transport fixture")
            assert error.value.code == "embedding_failed"
        else:
            assert embed("synthetic transport fixture") == [1.0, 0.0]
    finally:
        embed.close()
    assert [path for path, _ in requests] == ["/api/tags", "/api/embeddings"]
    assert json.loads(requests[1][1]) == {"model": MODEL, "prompt": "synthetic transport fixture"}
