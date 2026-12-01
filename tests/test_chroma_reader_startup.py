"""Reader startup boundaries for issue #7.

These checks use injected openers only. They never need a real user store.
"""

import importlib
import io
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from chroma_hybrid_retrieval import ChromaAccessError


@pytest.mark.parametrize("module_name", [
    "streamlit_groq_lama_chromadb_RAG_ETTS",
    "groq_lama_chromadb_RAG_ETTS",
])
def test_offline_cli_reports_missing_store_without_search_or_provider(module_name):
    module = importlib.import_module(module_name)
    searched = []
    output = io.StringIO()

    def missing_store(*_args):
        raise ChromaAccessError("missing_store")

    def must_not_search(*_args, **_kwargs):
        searched.append(True)
        raise AssertionError("reader failure must not reach search")

    status = module.main(
        ["--offline-search", "needle"],
        collection_opener=missing_store,
        searcher=must_not_search,
        stdout=output,
    )

    assert status == 1
    assert searched == []
    message = output.getvalue().lower()
    assert "missing_store" in message
    assert "ingest" in message or "choose" in message


def test_streamlit_offline_reader_uses_configured_store_and_collection(monkeypatch, tmp_path):
    app = importlib.import_module("streamlit_app")
    observed = []

    class Collection:
        id = "synthetic-selection"

        def validate(self):
            return self

    def open_selected(path, name):
        observed.append((path, name))
        return Collection()

    monkeypatch.setenv("EASY_RAG_CHROMA_DIR", str(tmp_path / "selected-store"))
    monkeypatch.setenv("EASY_RAG_CHROMA_COLLECTION", "selected_collection")
    monkeypatch.setattr(app, "open_local_collection", open_selected)
    monkeypatch.setattr(app, "search_documents", lambda *_args: [])

    assert app._offline_sources("needle") == []
    assert observed == [(str(tmp_path / "selected-store"), "selected_collection")]


def test_streamlit_failed_offline_search_clears_evidence_without_erasing_history(monkeypatch):
    app = importlib.import_module("streamlit_app")
    session = {
        "conversation_history": [{"role": "user", "content": "keep this"}],
        "current_sources": [{"citation_id": 1}],
        "current_citations": [1],
    }
    monkeypatch.setattr(app.st, "session_state", session)

    app.clear_search_evidence()

    assert session["current_sources"] == []
    assert session["current_citations"] == []
    assert session["conversation_history"] == [{"role": "user", "content": "keep this"}]


def test_streamlit_reader_failure_has_actionable_setup_guidance(monkeypatch):
    app = importlib.import_module("streamlit_app")
    message = app.reader_error_message(ChromaAccessError("missing_store"))

    assert "missing_store" in message
    assert "ingest" in message or "choose" in message


def test_streamlit_apptest_fresh_sessions_share_configuration_without_writes(monkeypatch, tmp_path):
    """Exercise the real Streamlit runtime without a configured Chroma store."""
    store = tmp_path / "fresh-store"
    monkeypatch.setenv("EASY_RAG_CHROMA_DIR", str(store))
    monkeypatch.setenv("EASY_RAG_CHROMA_COLLECTION", "selected_collection")
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    sessions = [AppTest.from_file(str(app_path)), AppTest.from_file(str(app_path))]
    for session in sessions:
        session.run(timeout=30)
        assert not session.exception
        assert session.session_state["generation_provider"] == "offline"
        assert session.session_state["generation_routers"] == {}

    assert not store.exists()

    first, second = sessions
    first.chat_input[0].set_value("needle").run(timeout=30)

    assert not first.exception
    assert first.session_state["current_sources"] == []
    assert first.session_state["current_citations"] == []
    assert second.session_state["conversation_history"] == []
    assert any(
        "ingest" in error.value.lower() or "select" in error.value.lower()
        for error in first.error
    )


def test_streamlit_source_path_uses_native_copyable_output():
    app = AppTest.from_string(
        """
        from streamlit_app import render_source_documents

        render_source_documents(
            [{"citation_id": 1, "file_path": "synthetic/example.html", "document": "Example"}],
            [1],
        )
        """
    ).run()
    assert not app.code
    button = next(button for button in app.button if button.label == "📋 Show Path")
    button.click().run()
    assert not app.exception
    assert app.code[0].value == str(Path("synthetic/example.html"))
