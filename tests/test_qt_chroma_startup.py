"""Synthetic Qt lifecycle regressions for issue #7.

These tests deliberately replace every Chroma boundary.  They must never
create a persistent store or contact a provider.
"""

from types import SimpleNamespace

import pytest

PyQt5 = pytest.importorskip("PyQt5")
from PyQt5.QtWidgets import QApplication, QComboBox, QLineEdit

import chromadb
import GUI_chromadb
import GUI_context
from GUI_chromadb import ChromaAccessError, ChromaDBMixin


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


class _StatusBar:
    def __init__(self):
        self.messages = []

    def showMessage(self, message, timeout=None):
        self.messages.append(str(message))


class _Window(ChromaDBMixin):
    def __init__(self, *, path="C:/synthetic/chroma", name="requested"):
        self.settings = {"chromadb_path": path, "collection_name": name}
        self.chromadb_path_edit = QLineEdit(path)
        self.collection_combo = QComboBox()
        self.collection_combo.setEditable(True)
        self.collection_combo.setCurrentText(name)
        self.statusBar = _StatusBar()
        self.collection = None
        self.chromadb_client = None
        self.invalidations = 0
        self.connection_states = []

    def update_settings_from_ui(self):
        # The lifecycle tests intentionally control the configured selection.
        return None

    def invalidate_direct_results(self):
        self.invalidations += 1

    def update_connection_status(self, text, color):
        self.connection_states.append((text, color))

    def isVisible(self):
        return False


def _selection(name="requested", identity=(17, 23)):
    return SimpleNamespace(
        name=name,
        id="collection-uuid",
        path="C:/synthetic/chroma",
        file_identity=identity,
        count=lambda: 1,
    )


def _forbid_legacy_client(*_args, **_kwargs):
    raise AssertionError("Qt must not construct a native Chroma client in the UI process")


def test_main_does_not_schedule_chroma_connection_on_idle(monkeypatch):
    """Fresh-install launch stays disconnected until an explicit user action."""
    import rag_gui

    scheduled = []

    class _App:
        def __init__(self, _argv):
            pass

        def setStyle(self, _style):
            pass

        def exec_(self):
            return 0

    class _WindowForMain:
        def show(self):
            pass

        def load_groq_models(self):
            pass

        def load_ollama_models(self):
            pass

        def connect_chromadb(self):
            raise AssertionError("idle launch must not connect")

    monkeypatch.setattr(rag_gui, "QApplication", _App)
    monkeypatch.setattr(rag_gui, "RAGChatGUI", _WindowForMain)
    monkeypatch.setattr(
        rag_gui.QTimer,
        "singleShot",
        lambda delay, callback: scheduled.append((delay, callback.__name__)),
    )

    with pytest.raises(SystemExit):
        rag_gui.main()

    assert "connect_chromadb" not in [name for _delay, name in scheduled]


def test_requested_missing_collection_never_falls_back_to_another(monkeypatch, qapp):
    """A named selection is a capability, not a preference to silently replace."""
    window = _Window(name="requested")
    opened = []
    monkeypatch.setattr(GUI_chromadb, "list_existing_collections", lambda _path: ["other"], raising=False)
    monkeypatch.setattr(
        GUI_chromadb,
        "open_existing_collection",
        lambda path, name: opened.append((path, name)) or _selection(name),
        raising=False,
    )
    monkeypatch.setattr(chromadb, "PersistentClient", _forbid_legacy_client)

    window.connect_chromadb(show_errors=False)

    assert opened == []
    assert window.collection is None
    assert window.collection_combo.currentText() == "requested"
    assert any("requested" in message.lower() and "select" in message.lower() for message in window.statusBar.messages)


def test_failed_reconnect_clears_old_selection_and_results(monkeypatch, qapp):
    """An empty/rejected reconnect cannot leave old evidence queryable."""
    window = _Window()
    old = _selection("old", identity=(1, 1))
    window.collection = old
    window.collection_combo.setCurrentText("requested")
    calls = []

    monkeypatch.setattr(GUI_chromadb, "list_existing_collections", lambda _path: calls.append("list") or [], raising=False)
    monkeypatch.setattr(GUI_chromadb, "open_existing_collection", lambda *_args: pytest.fail("must not open absent collection"), raising=False)
    monkeypatch.setattr(chromadb, "PersistentClient", _forbid_legacy_client)

    window.connect_chromadb(show_errors=False)

    assert calls == ["list"]
    assert window.collection is None
    assert window.invalidations >= 1
    assert any("no collections" in message.lower() and "ingestion" in message.lower() for message in window.statusBar.messages)


@pytest.mark.parametrize(
    ("code", "required_words"),
    [
        ("missing_store", ("choose", "ingest")),
        ("unavailable_store", ("retry", "access")),
    ],
)
def test_store_errors_have_distinct_actionable_guidance(monkeypatch, qapp, code, required_words):
    window = _Window()
    monkeypatch.setattr(GUI_chromadb, "list_existing_collections", lambda _path: (_ for _ in ()).throw(ChromaAccessError(code)), raising=False)
    monkeypatch.setattr(chromadb, "PersistentClient", _forbid_legacy_client)

    window.connect_chromadb(show_errors=False)

    text = " ".join(window.statusBar.messages).lower()
    assert all(word in text for word in required_words)
    assert window.collection is None


def test_context_request_carries_both_collection_and_file_identity(monkeypatch):
    """The worker can reject same-name replacement before evidence is published."""
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["request"] = kwargs["input"]
        return SimpleNamespace(returncode=0, stdout='{"success": true, "results": []}', stderr="")

    def validate(path, name, *, expected_id, expected_file_identity):
        captured["selection"] = (path, name, expected_id, expected_file_identity)

    monkeypatch.setattr(GUI_context, "validate_existing_collection", validate)
    monkeypatch.setattr(GUI_context.subprocess, "run", fake_run)
    settings = {
        "chromadb_path": "C:/synthetic/chroma",
        "collection_name": "requested",
        "collection_id": "collection-uuid",
        "chroma_file_identity": [17, 23],
        "embedding_model": "mxbai-embed-large",
        "top_k": 3,
        "alpha": 0.5,
        "beta": 0.3,
        "gamma": 0.2,
        "generation_provider": "ollama",
    }

    assert GUI_context.get_relevant_context_hybrid(settings, "question") == []

    import json
    request = json.loads(captured["request"])
    assert captured["selection"] == ("C:/synthetic/chroma", "requested", "collection-uuid", [17, 23])
    assert request["collection_id"] == "collection-uuid"
    assert request["chroma_file_identity"] == [17, 23]


def test_old_generation_is_discarded_when_selection_changes(monkeypatch):
    from GUI_chat import ChatFunctionalityMixin
    from chroma_hybrid_retrieval import ChromaSelection

    selection = ChromaSelection(
        "synthetic", "chosen", "fake-id", "default_tenant", "default_database", (1, 1),
    )
    failure = ChromaAccessError("changed")
    def validate(_selection):
        raise failure
    monkeypatch.setattr(ChromaSelection, "validate", validate)
    messages = []
    worker = SimpleNamespace(request_cancel=lambda: None)
    class Window(ChatFunctionalityMixin):
        _chat_request_worker = worker
        _chat_request_epoch = 1
        _chroma_selection_epoch = 1
        collection = selection
        statusBar = _StatusBar()

        def sender(self):
            return worker

        def on_error(self, message):
            messages.append(message)

        def _clear_chroma_selection(self):
            self.collection = None
            self._chroma_selection_epoch += 1

    window = Window()
    window.on_response_chunk("old private evidence")
    window.on_generation_result(SimpleNamespace(accepted=True))
    assert window.collection is None
    assert messages == [str(failure)]
    assert not hasattr(window, "_last_answer_result")
