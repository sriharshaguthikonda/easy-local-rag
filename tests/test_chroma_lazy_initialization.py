from pathlib import Path
import os
import subprocess
import sys
from textwrap import dedent

import pytest


ROOT = Path(__file__).resolve().parents[1]


def run_synthetic(tmp_path, body, *options):
    prelude = '''
    from pathlib import Path
    import os
    import socket
    import sqlite3
    import sys

    import chromadb
    from chromadb.config import Settings
    import chroma_hybrid_retrieval as hybrid
    from offline_search import open_local_collection, search_documents

    def deny_network(*args, **kwargs):
        raise AssertionError("Synthetic Chroma startup attempted network access")

    socket.socket.connect = deny_network
    socket.socket.connect_ex = deny_network
    socket.getaddrinfo = deny_network
    root = Path(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else None
    '''
    result = subprocess.run(
        [sys.executable, "-B", "-c", dedent(prelude) + dedent(body), str(tmp_path), *options],
        cwd=ROOT, capture_output=True, text=True, timeout=90,
        env={**os.environ, "ANONYMIZED_TELEMETRY": "FALSE"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("mode", ["absent", "empty-directory", "empty-sqlite", "foreign", "damaged"])
def test_refuses_uninitialized_or_unrecognized_store_without_mutation(tmp_path, mode):
    run_synthetic(tmp_path, '''
        path = root / "synthetic"
        database = path / "chroma.sqlite3"
        if mode != "absent":
            path.mkdir()
        if mode == "empty-sqlite":
            database.touch()
        if mode == "foreign":
            with sqlite3.connect(database) as db:
                db.execute("CREATE TABLE sample (payload TEXT)")
        if mode == "damaged":
            database.write_bytes(b"unrecognized contents")
        contents = database.read_bytes() if database.exists() else None
        files = sorted(path.iterdir()) if path.exists() else None
        try:
            open_local_collection(path, "synthetic_fixture")
        except Exception as exc:
            assert isinstance(exc, hybrid.ChromaAccessError), type(exc)
            expected = "missing_store" if mode in {"absent", "empty-directory"} else "corrupt"
            assert exc.code == expected, (exc.code, expected)
        else:
            raise AssertionError("Unexpected successful connection")
        assert (sorted(path.iterdir()) if path.exists() else None) == files
        assert (database.read_bytes() if database.exists() else None) == contents
        ''', mode)


def test_existing_store_lookup_is_exact_recoverable_and_preserves_data(tmp_path):
    run_synthetic(tmp_path, '''
        path = root / "synthetic"
        name = "synthetic_fixture"
        first = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        source = first.create_collection(name, embedding_function=None, metadata={"embedding_model": "fixture"})
        source.add(ids=["doc"], embeddings=[[1, 0]], documents=["Synthetically scoped evidence."])
        identity = str(source.id)
        try:
            open_local_collection(path, "missing_fixture")
        except Exception as exc:
            assert isinstance(exc, hybrid.ChromaAccessError) and exc.code == "missing_collection", type(exc)
        else:
            raise AssertionError("Missing name unexpectedly returned a collection")
        assert hybrid.list_existing_collections(path) == [name]
        selected = open_local_collection(path, name)
        assert isinstance(selected, hybrid.ChromaSelection) and selected.id == identity
        assert selected.count() == 1
        assert selected.get(limit=1, include=["documents"])["ids"] == ["doc"]
        results = search_documents(selected, "scoped")
        assert [(row["id"], row["collection_id"]) for row in results] == [("doc", identity)]
        assert source.metadata == {"embedding_model": "fixture"}
        assert source.get(include=["documents"])["documents"] == ["Synthetically scoped evidence."]
        first.delete_collection(name)
        destination = first.create_collection(name, embedding_function=None)
        assert str(destination.id) != identity
        try:
            selected.count()
        except hybrid.ChromaAccessError as exc:
            assert exc.code == "changed"
        else:
            raise AssertionError("Stale selection was rebound")
        assert open_local_collection(path, name).count() == 0
        ''')


def test_reader_refuses_altered_migration_catalog_before_native_open(tmp_path):
    run_synthetic(tmp_path, '''
        path = root / "synthetic"
        client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        client.create_collection("synthetic_fixture", embedding_function=None)
        database = path / "chroma.sqlite3"
        with sqlite3.connect(database) as db:
            db.execute("UPDATE migrations SET hash = ?", ("altered",))
            db.commit()
        before = database.read_bytes()
        try:
            open_local_collection(path, "synthetic_fixture")
        except Exception as exc:
            assert isinstance(exc, hybrid.ChromaAccessError) and exc.code == "incompatible", type(exc)
        else:
            raise AssertionError("Unexpected success with an incompatible migration catalog")
        assert database.read_bytes() == before
        ''')

def test_worker_failure_recovers_and_cloned_database_does_not_inherit_selection(tmp_path):
    run_synthetic(tmp_path, '''
        import shutil
        from unittest.mock import Mock, patch
        from embedding_contract import DEFAULT_EMBEDDING_MODEL

        path = root / "synthetic"
        name = "synthetic_fixture"
        selected = hybrid.open_writer_collection(path, name, DEFAULT_EMBEDDING_MODEL)
        assert hybrid.open_writer_collection(path, name, DEFAULT_EMBEDDING_MODEL) == selected
        hybrid.watcher_chunks(
            hybrid.persistent_selection(selected), DEFAULT_EMBEDDING_MODEL,
            ["row"], {"documents": ["Fixture evidence"], "embeddings": [[1, 0]]},
        )

        with patch.object(hybrid.subprocess, "run", Mock(return_value=Mock(returncode=1))):
            try:
                open_local_collection(path, name)
            except hybrid.ChromaAccessError as error:
                assert error.code == "unavailable_store"
            else:
                raise AssertionError("Worker failure was accepted")
        assert open_local_collection(path, name).count() == 1

        shutil.copytree(path, root / "clone")
        path.rename(root / "original")
        (root / "clone").rename(path)
        replacement = open_local_collection(path, name)
        assert replacement.id == selected.id
        assert replacement.file_identity != selected.file_identity
        for access in (
            selected.count,
            lambda: search_documents(selected, "fixture"),
            lambda: hybrid.watcher_chunks(hybrid.persistent_selection(selected), DEFAULT_EMBEDDING_MODEL, ["new"]),
        ):
            try:
                access()
            except hybrid.ChromaAccessError as error:
                assert error.code == "changed"
            else:
                raise AssertionError("The replacement inherited the prior selection")
        assert replacement.get(limit=1, include=["documents"])["documents"] == ["Fixture evidence"]
    ''')


def test_pre_rewrite_validation_refuses_unusable_collections(tmp_path):
    run_synthetic(tmp_path, '''
        from embedding_contract import DEFAULT_EMBEDDING_MODEL, EmbeddingContractError

        path = root / "synthetic"
        name = "synthetic_fixture"
        model = DEFAULT_EMBEDDING_MODEL
        selected = hybrid.open_writer_collection(path, name, model)

        def preflight(wanted):
            hybrid.validate_existing_collection(
                path, name, embedding_model=wanted, expected_id=selected.id,
                expected_file_identity=selected.file_identity,
            )

        try:
            preflight(model)
        except hybrid.ChromaAccessError as error:
            assert error.code == "empty_collection"
        else:
            raise AssertionError("An empty collection reached the rewrite boundary")

        hybrid.watcher_chunks(
            hybrid.persistent_selection(selected), model,
            ["row"], {"documents": ["Synthetic evidence"], "embeddings": [[1, 0]]},
        )
        try:
            preflight("different-fixture-model")
        except EmbeddingContractError:
            pass
        else:
            raise AssertionError("An incompatible collection reached the rewrite boundary")
        preflight(model)
    ''')


def test_selection_rejects_a_retargeted_store_alias(tmp_path):
    run_synthetic(tmp_path, '''
        import subprocess
        from embedding_contract import DEFAULT_EMBEDDING_MODEL

        original, replacement, alias = (root / name for name in ("original", "replacement", "chroma"))
        name = "synthetic_fixture"
        model = DEFAULT_EMBEDDING_MODEL
        first = hybrid.open_writer_collection(original, name, model)
        second = hybrid.open_writer_collection(replacement, name, model)

        def point_to(target):
            if os.name == "nt":
                subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(alias), str(target)], check=True)
            else:
                alias.symlink_to(target, target_is_directory=True)

        point_to(original)
        selected = open_local_collection(alias, name)
        assert selected.id == first.id
        selected.validate()
        writer_selections = []
        if os.name == "nt":
            sys.path.insert(0, os.getcwd())
            os.chdir(root)
            import Text_embeddings_to_chromadb_python as csv_writer
            import monitor_file_changes_update_chromaDB as watcher
            csv_writer.collection_name = watcher.collection_name = name
            writer_selections = [
                csv_writer.init_chromadb(),
                watcher.FileChangeHandler(root, root / "vault.json")._get_writer_collection(),
            ]
            assert all(writer.id == first.id for writer in writer_selections)
        if os.name == "nt":
            alias.rmdir()
        else:
            alias.unlink()
        point_to(replacement)
        for previous in [selected, *writer_selections]:
            try:
                previous.validate()
            except hybrid.ChromaAccessError as error:
                assert error.code == "changed"
            else:
                raise AssertionError("A retargeted alias retained store access")
        assert first.count() == 0 and second.count() == 0
        assert open_local_collection(alias, name).id == second.id
    ''')
