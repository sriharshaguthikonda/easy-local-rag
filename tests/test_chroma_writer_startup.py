"""Fresh-install lifecycle checks for maintained Chroma writers."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def watcher_module(monkeypatch):
    """Import the watcher with only deterministic, local processing helpers."""
    import nltk

    monkeypatch.setattr(nltk, "download", lambda *args, **kwargs: None)
    monkeypatch.setitem(
        sys.modules,
        "Semantic_chunking",
        SimpleNamespace(
            extract_text_from_html=lambda path: "fixture",
            split_into_chunks=lambda text: [{"text": text}],
            generate_chunk_id=lambda text: "fixture-id",
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "Generate_embeddings",
        SimpleNamespace(check_gpu_temperature=lambda: None),
    )
    monkeypatch.delitem(sys.modules, "monitor_file_changes_update_chromaDB", raising=False)
    yield lambda: importlib.import_module("monitor_file_changes_update_chromaDB")
    sys.modules.pop("monitor_file_changes_update_chromaDB", None)


def test_watcher_import_never_opens_or_creates_a_chroma_store(monkeypatch, watcher_module):
    import chromadb

    opened = Mock(side_effect=AssertionError("watcher import opened Chroma"))
    monkeypatch.setattr(chromadb, "PersistentClient", opened)

    watcher_module()

    opened.assert_not_called()


def test_watcher_retries_a_failed_lazy_writer_open(monkeypatch, tmp_path, watcher_module):
    watcher = watcher_module()
    handler = watcher.FileChangeHandler(str(tmp_path), str(tmp_path / "vault.json"))
    client = object()
    selected = object()
    opened = Mock(side_effect=[RuntimeError("locked"), selected])
    monkeypatch.setattr(watcher.chromadb, "PersistentClient", Mock(return_value=client))
    monkeypatch.setattr(watcher, "open_collection_for_embedding_write", opened)

    with pytest.raises(RuntimeError, match="locked"):
        handler._get_writer_collection()

    assert handler._get_writer_collection() is selected
    assert opened.call_count == 2


def test_context_checks_database_before_provider_rewrite(monkeypatch):
    import context_retrieval
    from chroma_hybrid_retrieval import RetrievalError

    rewrite = Mock(return_value=("rewritten", {}))
    monkeypatch.setattr(context_retrieval, "rewrite_input_and_generate_synonyms", rewrite)
    monkeypatch.setattr(
        context_retrieval,
        "_ensure_collection",
        Mock(side_effect=RetrievalError("Choose an existing Chroma database and retry.")),
    )
    embed = Mock()
    monkeypatch.setattr(context_retrieval.ollama, "embeddings", embed)

    with pytest.raises(RuntimeError, match="Choose an existing Chroma database"):
        context_retrieval.get_relevant_context_hybrid("needle", rewrite=True)

    rewrite.assert_not_called()
    embed.assert_not_called()
