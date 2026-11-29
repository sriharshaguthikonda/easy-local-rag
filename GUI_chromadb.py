"""Qt's fail-closed boundary for existing local Chroma stores.

The UI never owns a native Chroma client. Storage helpers execute native work
in their isolated worker and return a serializable selection descriptor.
"""

from PyQt5.QtWidgets import QFileDialog, QMessageBox

from chroma_hybrid_retrieval import (
    ChromaAccessError,
    list_existing_collections,
    open_existing_collection,
)


class ChromaDBMixin:
    """Chroma selection helpers. A selection is not a native collection handle."""

    def browse_chromadb_path(self):
        path = QFileDialog.getExistingDirectory(self, "Select existing ChromaDB Directory")
        if path:
            self.chromadb_path_edit.setText(path)

    def _clear_chroma_selection(self, *_):
        self.collection = None
        # Compatibility attribute only; native clients must never be stored here.
        self.chromadb_client = None
        self._chroma_selection_epoch = getattr(self, "_chroma_selection_epoch", 0) + 1
        worker = getattr(self, "chat_worker", None)
        if worker is not None:
            worker.request_cancel()
        for label in ("context_display", "collection_tree", "stats_display"):
            widget = getattr(self, label, None)
            if widget is not None:
                widget.clear()
        self._last_offline_search_sources = []
        self._last_answer_result = None
        if hasattr(self, "update_connection_status"):
            self.update_connection_status("Disconnected · Choose a store and connect", "#F39C12")
        if hasattr(self, "invalidate_direct_results"):
            self.invalidate_direct_results()

    def _set_collection_names(self, names, requested):
        self.collection_combo.blockSignals(True)
        self.collection_combo.clear()
        for name in names:
            self.collection_combo.addItem(name)
        if requested:
            index = self.collection_combo.findText(requested)
            if index >= 0:
                self.collection_combo.setCurrentIndex(index)
            else:
                # Keep an explicit unavailable selection visible; never select a fallback.
                self.collection_combo.setCurrentText(requested)
        elif hasattr(self.collection_combo, "setCurrentIndex"):
            self.collection_combo.setCurrentIndex(-1)
        self.collection_combo.blockSignals(False)

    def _show_access_error(self, error, show_errors):
        message = str(error) if isinstance(error, ChromaAccessError) else str(ChromaAccessError("unavailable_store"))
        self.statusBar.showMessage(message, 8000)
        if hasattr(self, "update_connection_status"):
            self.update_connection_status("Disconnected", "#E74C3C")
        if show_errors and self.isVisible():
            QMessageBox.critical(self, "ChromaDB connection", message)

    def connect_chromadb(self, show_errors=True):
        """Explicitly select one existing collection; never create or substitute it."""
        self.update_settings_from_ui()
        path = self.settings.get("chromadb_path", "")
        requested = self.settings.get("collection_name", "").strip()
        self._clear_chroma_selection()
        self.statusBar.showMessage("Checking selected local Chroma store…")
        try:
            names = list_existing_collections(path)
            self._set_collection_names(names, requested)
            if not names:
                self.statusBar.showMessage(
                    "No collections found. Choose a populated store or run supported ingestion.", 8000
                )
                if hasattr(self, "update_connection_status"):
                    self.update_connection_status("Disconnected (no collections)", "#F39C12")
                return
            if not requested or requested not in names:
                message = "Select an existing collection, then connect."
                if requested:
                    message = f"Collection '{requested}' is unavailable. {message}"
                self.statusBar.showMessage(message, 8000)
                if hasattr(self, "update_connection_status"):
                    self.update_connection_status("Disconnected (select collection)", "#F39C12")
                return
            selection = open_existing_collection(path, requested)
            empty = selection.count() == 0
        except ChromaAccessError as error:
            self._show_access_error(error, show_errors)
            return
        except Exception as error:
            # A worker failure is unavailable, not an empty database.
            self._show_access_error(error, show_errors)
            return

        self.collection = selection
        message = str(ChromaAccessError("empty_collection")) if empty else f"Connected to collection: {selection.name}"
        self.statusBar.showMessage(message, 8000)
        if hasattr(self, "update_connection_status"):
            status = f"Connected (empty): {selection.name}" if empty else f"Connected: {selection.name}"
            self.update_connection_status(status, "#F39C12" if empty else "#2ECC71")

    def refresh_collections(self):
        """Refresh names through the isolated reader without selecting a fallback."""
        self.update_settings_from_ui()
        requested = self.settings.get("collection_name", "").strip()
        self._clear_chroma_selection()
        try:
            names = list_existing_collections(self.settings.get("chromadb_path", ""))
            self._set_collection_names(names, requested)
            self.statusBar.showMessage(
                "Choose a collection, then connect." if names else
                "No collections found. Choose a populated store or ingest documents, then retry.",
                8000,
            )
        except ChromaAccessError as error:
            self._show_access_error(error, show_errors=False)

    def refresh_stats(self):
        if not self.collection:
            self.stats_display.setText("No collection connected.")
            return
        try:
            count = self.collection.count()
            self.stats_display.setPlainText(
                f"**Collection Statistics**\n\nCollection Name: {self.collection.name}\n"
                f"Total Documents: {count}\n\nCurrent Settings:\n"
                f"- Embedding Model: {self.settings.get('embedding_model')}\n"
                f"- Groq Model: {self.settings.get('groq_model')}\n"
                f"- Top K: {self.settings.get('top_k')}"
            )
        except ChromaAccessError as error:
            self._clear_chroma_selection()
            self.stats_display.setText(str(error))
