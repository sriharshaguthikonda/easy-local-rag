"""Synthetic Qt lifecycle regressions for issue #7.

These tests deliberately replace every Chroma boundary.  They must never
create a persistent store or contact a provider.
"""

from types import SimpleNamespace

import pytest

PyQt5 = pytest.importorskip("PyQt5")
from PyQt5.QtCore import QObject, pyqtSlot
from PyQt5.QtWidgets import QApplication, QComboBox, QLineEdit, QPushButton

import chromadb
import GUI_chromadb
import GUI_context
import GUI_direct_search
import GUI_settings
from GUI_chat import ChatFunctionalityMixin
from GUI_chromadb import ChromaAccessError, ChromaDBMixin
from GUI_workers import ChatWorker
from chroma_hybrid_retrieval import ChromaSelection
from generation_models import GenerationError


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


class _StatusBar:
    def __init__(self):
        self.messages = []

    def showMessage(self, message, timeout=None):
        self.messages.append(str(message))


class _Button:
    def __init__(self):
        self.enabled = True

    def setEnabled(self, enabled):
        self.enabled = bool(enabled)


class _DirectErrorWindow(QObject, GUI_direct_search.DirectSearchMixin, ChatFunctionalityMixin):
    def __init__(self, worker):
        super().__init__()
        self._direct_worker = worker
        self._direct_request_scope = ("synthetic",)
        self.statusBar = _StatusBar()
        self.send_btn = _Button()
        self.search_only_btn = _Button()
        self.stop_btn = _Button()
        self.messages = []
        self.stages = []

    def _direct_scope(self):
        return self._direct_request_scope

    def set_progress_stage(self, stage):
        self.stages.append(stage)

    def append_message(self, sender, message, color, start_only=False):
        self.messages.append((sender, message))

    @pyqtSlot(bool)
    def report_button_error(self, _checked=False):
        self.on_error("The selected store is unavailable; retry after reconnecting.")


class _ChatFailureWindow(QObject, ChatFunctionalityMixin):
    def __init__(self, selection, worker):
        super().__init__()
        self.collection = selection
        self.chat_worker = worker
        self._chat_request_worker = worker
        self._chat_request_epoch = 0
        self._chroma_selection_epoch = 0
        self.context_sources = [{"document": "evidence from the old store"}]
        self.chat_display = SimpleNamespace(append=lambda _text: None)
        self.statusBar = _StatusBar()
        self.send_btn = _Button()
        self.search_only_btn = _Button()
        self.stop_btn = _Button()
        self.messages = []
        self.stages = []

    def set_progress_stage(self, stage):
        self.stages.append(stage)

    def append_message(self, sender, message, color, start_only=False):
        self.messages.append((sender, message))

    def _clear_chroma_selection(self, *_args):
        self.collection = None
        self.context_sources = []
        self._chroma_selection_epoch += 1


@pytest.mark.parametrize("just_search", [True, False])
@pytest.mark.parametrize("code", ["chroma_search_timeout", "changed"])
def test_search_deadline_keeps_the_selection_but_store_change_clears_it(
    qapp, monkeypatch, just_search, code,
):
    selection = object()
    window = _ChatFailureWindow(selection, None)
    window.settings = {"just_search": just_search}
    window.chat_input = SimpleNamespace(toPlainText=lambda: "fixture", clear=lambda: None)
    window.update_settings_from_ui = lambda: None
    window.on_context_ready = lambda _rows: None
    errors = []
    window.on_error = errors.append

    def fail(*_args, **_kwargs):
        raise ChromaAccessError(code)

    monkeypatch.setattr("offline_search.search_documents", fail)
    window.get_relevant_context_hybrid = fail
    window._do_send()

    assert errors == [str(ChromaAccessError(code))]
    assert window.collection is (selection if code == "chroma_search_timeout" else None)
    assert window.chat_worker is None


def _direct_worker():
    return GUI_direct_search.DirectSearchSubprocessWorker(
        query="question",
        chroma_path="C:/synthetic/chroma",
        collection_name="requested",
        embed_model="mxbai-embed-large",
        rewrite_model="saved-model",
        n_results=1,
        include=[],
    )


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

    def validate(path, name, *, expected_id, expected_file_identity, embedding_model=None):
        captured["selection"] = (path, name, expected_id, expected_file_identity)
        captured["embedding_model"] = embedding_model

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
    assert captured["embedding_model"] == "mxbai-embed-large"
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


def test_direct_search_error_signal_is_visible_and_actionable(monkeypatch, qapp):
    worker = _direct_worker()
    window = _DirectErrorWindow(worker)

    def fail_validation(*_args, **_kwargs):
        raise ChromaAccessError("unavailable_store")

    monkeypatch.setattr(GUI_direct_search, "validate_existing_collection", fail_validation)
    worker.error_occurred.connect(window._on_direct_worker_error)

    worker.start()
    assert worker.wait(2000)
    qapp.processEvents()

    assert any("search failed" in status.lower() for status in window.statusBar.messages)
    assert any("retry" in status.lower() or "access" in status.lower() for status in window.statusBar.messages)


def test_synchronous_button_error_is_not_filtered_as_stale_worker_signal(qapp):
    worker = _direct_worker()
    window = _DirectErrorWindow(worker)
    button = QPushButton()
    button.clicked.connect(window.report_button_error)

    button.click()
    qapp.processEvents()

    assert len(window.messages) == 1
    assert window.messages[0][0] == "System"
    assert "retry" in window.messages[0][1].lower()
    assert window.stages == ["error"]


@pytest.mark.parametrize("cancel_requested", [False, True])
def test_chat_worker_nonaccepted_result_revalidates_selection(
    monkeypatch, qapp, cancel_requested,
):
    selection = ChromaSelection(
        "synthetic", "chosen", "collection-id", "default_tenant", "default_database", (1, 1),
    )
    failure = ChromaAccessError("changed")
    validation_calls = []

    def validate(current):
        validation_calls.append(current)
        raise failure

    monkeypatch.setattr(ChromaSelection, "validate", validate)
    settings = GUI_settings.DEFAULT_SETTINGS.copy()
    settings.update({"generation_provider": "ollama", "ollama_model": "local-model"})

    class FailingRouter:
        def generate(self, **_kwargs):
            raise GenerationError("provider_error", "synthetic provider failure")

    worker = ChatWorker(
        "question", settings,
        [{"id": "doc-1", "meta": {"file_name": "doc.txt"}, "document": "evidence"}],
        [], router=FailingRouter(),
    )
    window = _ChatFailureWindow(selection, worker)
    worker.generation_result.connect(window.on_generation_result)
    worker.response_complete.connect(window.on_response_complete)
    worker.error_occurred.connect(window.on_error)
    worker.status_update.connect(window.on_status_update)
    if cancel_requested:
        assert worker.request_cancel()

    worker.run()

    assert validation_calls == [selection]
    assert window.collection is None
    assert window.context_sources == []


def test_chat_worker_nonaccepted_result_preserves_valid_selection(monkeypatch, qapp):
    selection = ChromaSelection(
        "synthetic", "chosen", "collection-id", "default_tenant", "default_database", (1, 1),
    )
    validation_calls = []
    monkeypatch.setattr(
        ChromaSelection, "validate", lambda current: validation_calls.append(current),
    )
    settings = GUI_settings.DEFAULT_SETTINGS.copy()
    settings.update({"generation_provider": "ollama", "ollama_model": "local-model"})

    class FailingRouter:
        def generate(self, **_kwargs):
            raise GenerationError("provider_error", "synthetic provider failure")

    worker = ChatWorker(
        "question", settings,
        [{"id": "doc-1", "meta": {"file_name": "doc.txt"}, "document": "evidence"}],
        [], router=FailingRouter(),
    )
    window = _ChatFailureWindow(selection, worker)
    worker.generation_result.connect(window.on_generation_result)
    worker.response_complete.connect(window.on_response_complete)
    worker.error_occurred.connect(window.on_error)
    worker.status_update.connect(window.on_status_update)

    worker.run()

    assert validation_calls == [selection]
    assert window.collection is selection
    assert window.context_sources == [{"document": "evidence from the old store"}]
