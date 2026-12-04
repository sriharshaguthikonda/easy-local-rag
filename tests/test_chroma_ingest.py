import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings


ROOT = Path(__file__).resolve().parents[1]
MODEL = "mxbai-embed-large"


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


def _create_labelled_store(path, collection="fixture"):
    client = chromadb.PersistentClient(
        path=str(path), settings=Settings(anonymized_telemetry=False)
    )
    client.create_collection(
        collection, embedding_function=None, metadata={"embedding_model": MODEL}
    )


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

    client = chromadb.PersistentClient(
        path=str(store), settings=Settings(anonymized_telemetry=False)
    )
    assert client.get_collection("fixture", embedding_function=None).count() == 0


def test_sync_noop_and_update_refresh_native_lexical_results(tmp_path):
    from chroma_hybrid_retrieval import search_store
    from chroma_ingest import sync

    root = tmp_path / "sources"
    root.mkdir()
    source = root / "article.txt"
    source.write_text("original-only-token", encoding="utf-8")
    store = tmp_path / "chroma"
    _create_labelled_store(store)

    embedded = []

    def embed(text):
        embedded.append(text)
        return [1.0, 0.0]

    first = sync(root, store, "fixture", MODEL, embed=embed)
    assert first["added"] >= 1
    assert embedded
    embedded.clear()

    def unexpected_embed(_text):
        raise AssertionError("unchanged sources must not be embedded")

    second = sync(root, store, "fixture", MODEL, embed=unexpected_embed)
    assert second["unchanged"] >= 1
    assert not embedded

    source.write_text("updated-only-token", encoding="utf-8")
    replaced = sync(root, store, "fixture", MODEL, embed=embed)
    assert replaced["replaced"] >= 1

    rows = search_store(
        store,
        "fixture",
        "updated-only-token",
        vector_weight=0,
        lexical_weight=1,
        top_k=5,
    )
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
    client = chromadb.PersistentClient(
        path=str(store), settings=Settings(anonymized_telemetry=False)
    )
    collection = client.get_collection("fixture", embedding_function=None)
    original_rows = collection.get(include=["documents", "metadatas"])
    original_ids = set(original_rows["ids"])

    renamed = root / "renamed.txt"
    original.rename(renamed)
    rename_result = sync(root, store, "fixture", MODEL, embed=lambda _text: [1.0, 0.0])
    assert rename_result["renamed"] >= 1
    renamed_rows = collection.get(include=["documents", "metadatas"])
    assert set(renamed_rows["ids"]) == original_ids
    assert {meta["file_name"] for meta in renamed_rows["metadatas"]} == {str(renamed.resolve())}

    shutil.copyfile(renamed, root / "copy.txt")
    copy_result = sync(root, store, "fixture", MODEL, embed=lambda _text: [1.0, 0.0])
    assert copy_result["added"] >= 1
    copied_rows = collection.get(include=["documents", "metadatas"])
    assert {meta["file_name"] for meta in copied_rows["metadatas"]} == {
        str(renamed.resolve()), str((root / "copy.txt").resolve())
    }
    assert len(copied_rows["ids"]) > len(original_ids)
