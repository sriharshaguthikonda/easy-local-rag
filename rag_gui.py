
import os
import sys
import json
import io
import threading
import queue
import asyncio
from datetime import datetime
from html import escape
from pathlib import Path
from urllib.parse import urljoin

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QLineEdit, QPushButton, QLabel, QComboBox, QSpinBox,
    QDoubleSpinBox, QTabWidget, QGroupBox, QFormLayout, QSplitter,
    QListWidget, QListWidgetItem, QFileDialog, QMessageBox, QCheckBox,
    QSlider, QScrollArea, QFrame, QStatusBar, QProgressBar, QToolBar,
    QAction, QTreeWidget, QTreeWidgetItem, QStyle, QStyleFactory,
    QInputDialog
)
from PyQt5.QtCore import Qt, QTimer, QSize, QSettings
from PyQt5.QtGui import QFont, QColor, QPalette, QIcon, QTextCharFormat

import numpy as np
from rank_bm25 import BM25Okapi
import subprocess

from GUI_chat import ChatFunctionalityMixin
from GUI_models import ModelLoadingMixin
from GUI_chromadb import ChromaAccessError, ChromaDBMixin
from GUI_direct_search import DirectSearchMixin

import GUI_settings
import GUI_theme
import GUI_context

import nest_asyncio
from dotenv import load_dotenv
import ollama

nest_asyncio.apply()
load_dotenv()


# =========================================================================
# GLOBAL EXCEPTION HOOK FOR DEBUGGING
# =========================================================================

def _global_excepthook(exc_type, exc_value, exc_traceback):
    """Log any uncaught exceptions to help debug crashes."""
    import traceback as _tb
    print("\n========== UNCAUGHT EXCEPTION ==========")
    _tb.print_exception(exc_type, exc_value, exc_traceback)
    print("=======================================\n")


sys.excepthook = _global_excepthook


 # ============================================================================
 # WORKER THREADS
 # ============================================================================


# ============================================================================
# MAIN WINDOW
# ============================================================================

class RAGChatGUI(ChromaDBMixin, DirectSearchMixin, ModelLoadingMixin, ChatFunctionalityMixin, QMainWindow):
    def __init__(self):
        print("  __init__ started")
        super().__init__()
        self.setWindowTitle("RAG Chat Assistant")
        self.setGeometry(100, 100, 1400, 900)
        print("  Window geometry set")
        
        # State
        self.collection = None
        self.chromadb_client = None
        self.conversation_history = []
        self.chat_worker = None
        self.tts_workers = []  # Track all TTS workers
        self.is_dark_theme = True
        self.tts_enabled = False
        self._tts_sentences = []
        self.qsettings = QSettings("easy-local-rag", "RAGChatGUI")
        # Self-test controls
        self.self_test_enabled = os.getenv("DIRECT_SEARCH_SELF_TEST", "0") == "1"
        self.self_test_interval_ms = int(os.getenv("DIRECT_SEARCH_SELF_TEST_MS", "20000"))
        self.self_test_query = os.getenv("DIRECT_SEARCH_SELF_TEST_QUERY", "orchitis Aspire")
        self._self_test_running = False
        
        # Default settings
        self.settings = GUI_settings.DEFAULT_SETTINGS.copy()
        print("  Settings initialized")
        
        print("  Calling init_ui...")
        self.init_ui()
        print("  Calling apply_dark_theme...")
        self.apply_dark_theme()
        print("  Calling load_settings...")
        self.load_settings()
        print("  __init__ complete - Chroma is disconnected")
        
    def init_ui(self):
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Horizontal)
        self.main_splitter = splitter
        main_layout.addWidget(splitter)
        
        # Left panel - Settings
        settings_widget = self.create_settings_panel()
        splitter.addWidget(settings_widget)
        
        # Center panel - Chat
        chat_widget = self.create_chat_panel()
        splitter.addWidget(chat_widget)
        
        # Right panel - Context/Search
        context_widget = self.create_context_panel()
        splitter.addWidget(context_widget)
        
        # Set splitter sizes
        splitter.setSizes([300, 600, 400])
        self.restore_window_state()
        
        # Toolbar
        self.create_toolbar()
        
        # Status bar
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setVisible(False)
        self.statusBar.addPermanentWidget(self.progress_bar)
        self.statusBar.showMessage("Choose an existing Chroma store and connect, or ingest documents first.")

        # Self-test: schedule after UI is ready; will wait for Chroma connection
        if self.self_test_enabled:
            print(
                "[SelfTest] Direct search self-test enabled; query=%r interval_ms=%s"
                % (self.self_test_query, self.self_test_interval_ms),
                flush=True,
            )
            QTimer.singleShot(500, self.maybe_start_direct_search_self_test)
        
    def create_toolbar(self):
        toolbar = QToolBar("Main Toolbar")
        toolbar.setIconSize(QSize(24, 24))
        self.addToolBar(toolbar)
        
        # Theme toggle
        theme_action = QAction("🌙 Toggle Theme", self)
        theme_action.triggered.connect(self.toggle_theme)
        toolbar.addAction(theme_action)
        
        # TTS toggle
        self.tts_action = QAction("Allow cloud speech (Google)", self)
        self.tts_action.setCheckable(True)
        self.tts_action.setToolTip("Send accepted assistant answers to Google Text-to-Speech for playback")
        self.tts_action.toggled.connect(self.toggle_tts)
        toolbar.addAction(self.tts_action)
        
        toolbar.addSeparator()
        
        # Clear chat
        clear_action = QAction("🗑️ Clear Chat", self)
        clear_action.triggered.connect(self.clear_chat)
        toolbar.addAction(clear_action)
        
        # Export chat
        export_action = QAction("💾 Export Chat", self)
        export_action.triggered.connect(self.export_chat)
        toolbar.addAction(export_action)
        
        toolbar.addSeparator()
        
        # Reconnect DB
        reconnect_action = QAction("🔄 Reconnect Chroma", self)
        reconnect_action.triggered.connect(lambda: self.connect_chromadb())
        toolbar.addAction(reconnect_action)
        self.connection_status_label = QLabel("Disconnected · Choose a store and connect")
        self.connection_status_label.setStyleSheet("color: #E74C3C; margin-left: 8px;")
        toolbar.addWidget(self.connection_status_label)
        
        # Save settings
        save_settings_action = QAction("⚙️ Save Settings", self)
        save_settings_action.triggered.connect(self.save_settings)
        toolbar.addAction(save_settings_action)
        
    def create_settings_panel(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(280)
        scroll.setMaximumWidth(400)
        
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(10)
        
        # Models Group
        models_group = QGroupBox("🤖 Models")
        models_layout = QFormLayout()
        
        self.embedding_model_combo = QComboBox()
        self.embedding_model_combo.addItems(['mxbai-embed-large', 'nomic-embed-text', 'all-minilm'])
        self.embedding_model_combo.setEditable(True)
        models_layout.addRow("Embedding:", self.embedding_model_combo)
        
        self.groq_model_combo = QComboBox()
        self.groq_model_combo.setEditable(True)
        models_layout.addRow("Groq Model:", self.groq_model_combo)
        
        self.groq_rewrite_combo = QComboBox()
        self.groq_rewrite_combo.setEditable(True)
        models_layout.addRow("Rewrite Model:", self.groq_rewrite_combo)
        
        # Refresh models button
        refresh_models_btn = QPushButton("Refresh Groq Models")
        refresh_models_btn.clicked.connect(
            lambda _checked=False: self.load_groq_models(refresh=True)
        )
        models_layout.addRow("", refresh_models_btn)
        
        self.ollama_model_combo = QComboBox()
        self.ollama_model_combo.setEditable(True)
        models_layout.addRow("Ollama Model:", self.ollama_model_combo)
        
        # Refresh Ollama models button
        refresh_ollama_btn = QPushButton("Refresh Ollama Models")
        refresh_ollama_btn.clicked.connect(
            lambda _checked=False: self.load_ollama_models(refresh=True)
        )
        models_layout.addRow("", refresh_ollama_btn)

        # Generation provider is explicit: its model menu and router stay in
        # the same provider scope, so a stale Groq preference cannot trigger a
        # silent Ollama switch.
        self.generation_provider_combo = QComboBox()
        self.generation_provider_combo.addItems(["groq", "ollama", "lmstudio"])
        self.generation_provider_combo.setCurrentText(
            self.settings.get("generation_provider", "groq")
        )
        self.generation_provider_combo.currentTextChanged.connect(
            self.on_generation_provider_changed
        )
        models_layout.addRow("Generation Provider:", self.generation_provider_combo)

        self.strict_generation_model_checkbox = QCheckBox(
            "Strict model pin (disable same-provider fallback)"
        )
        self.strict_generation_model_checkbox.setChecked(
            bool(self.settings.get("strict_generation_model", False))
        )
        models_layout.addRow("", self.strict_generation_model_checkbox)
        
        models_group.setLayout(models_layout)
        layout.addWidget(models_group)
        
        # ChromaDB Group
        db_group = QGroupBox("🗄️ ChromaDB")
        db_layout = QFormLayout()
        
        self.chromadb_path_edit = QLineEdit()
        self.chromadb_path_edit.setText(self.settings['chromadb_path'])
        db_layout.addRow("Path:", self.chromadb_path_edit)
        
        path_btn = QPushButton("Browse...")
        path_btn.clicked.connect(self.browse_chromadb_path)
        db_layout.addRow("", path_btn)
        
        self.collection_combo = QComboBox()
        self.collection_combo.setEditable(True)
        self.collection_combo.setCurrentText(self.settings["collection_name"])
        db_layout.addRow("Collection:", self.collection_combo)
        
        refresh_btn = QPushButton("🔄 Refresh Collections")
        refresh_btn.clicked.connect(self.refresh_collections)
        db_layout.addRow("", refresh_btn)
        connect_btn = QPushButton("Connect")
        connect_btn.clicked.connect(lambda: self.connect_chromadb())
        db_layout.addRow("", connect_btn)
        self.enter_to_send_checkbox = QCheckBox("Enter to send (Shift+Enter for newline)")
        self.enter_to_send_checkbox.stateChanged.connect(self.update_chat_input_placeholder)
        db_layout.addRow("", self.enter_to_send_checkbox)
        
        db_group.setLayout(db_layout)
        layout.addWidget(db_group)
        
        # Search Parameters Group
        search_group = QGroupBox("🔍 Search Parameters")
        search_layout = QFormLayout()
        
        self.top_k_spin = QSpinBox()
        self.top_k_spin.setRange(1, 50)
        self.top_k_spin.setValue(5)
        search_layout.addRow("Top K:", self.top_k_spin)
        
        self.alpha_spin = QDoubleSpinBox()
        self.alpha_spin.setRange(0, 1)
        self.alpha_spin.setSingleStep(0.1)
        self.alpha_spin.setValue(0.5)
        search_layout.addRow("Alpha (Vector):", self.alpha_spin)
        
        self.beta_spin = QDoubleSpinBox()
        self.beta_spin.setRange(0, 1)
        self.beta_spin.setSingleStep(0.1)
        self.beta_spin.setValue(0.3)
        search_layout.addRow("Beta (Keyword):", self.beta_spin)
        
        self.gamma_spin = QDoubleSpinBox()
        self.gamma_spin.setRange(0, 1)
        self.gamma_spin.setSingleStep(0.1)
        self.gamma_spin.setValue(0.2)
        search_layout.addRow("Gamma (BM25):", self.gamma_spin)
        
        self.lambda_mmr_spin = QDoubleSpinBox()
        self.lambda_mmr_spin.setRange(0, 1)
        self.lambda_mmr_spin.setSingleStep(0.1)
        self.lambda_mmr_spin.setValue(0.5)
        search_layout.addRow("Lambda MMR:", self.lambda_mmr_spin)
        
        search_group.setLayout(search_layout)
        layout.addWidget(search_group)
        
        # TTS Group
        tts_group = QGroupBox("🔊 Text-to-Speech")
        tts_layout = QFormLayout()
        
        self.tts_speed_spin = QDoubleSpinBox()
        self.tts_speed_spin.setRange(0.5, 3.0)
        self.tts_speed_spin.setSingleStep(0.1)
        self.tts_speed_spin.setValue(1.4)
        tts_layout.addRow("Speed:", self.tts_speed_spin)
        
        self.tts_volume_spin = QDoubleSpinBox()
        self.tts_volume_spin.setRange(0, 1)
        self.tts_volume_spin.setSingleStep(0.1)
        self.tts_volume_spin.setValue(0.5)
        tts_layout.addRow("Volume:", self.tts_volume_spin)
        
        self.tts_lang_combo = QComboBox()
        self.tts_lang_combo.addItems(['en', 'es', 'fr', 'de', 'it', 'pt'])
        tts_layout.addRow("Language:", self.tts_lang_combo)
        
        self.tts_tld_combo = QComboBox()
        self.tts_tld_combo.addItems(['co.uk', 'com', 'com.au', 'co.in'])
        tts_layout.addRow("Accent:", self.tts_tld_combo)
        
        tts_group.setLayout(tts_layout)
        layout.addWidget(tts_group)
        
        # System Message Group
        sys_group = QGroupBox("📝 System Message")
        sys_layout = QVBoxLayout()
        
        self.system_message_edit = QTextEdit()
        self.system_message_edit.setMaximumHeight(100)
        self.system_message_edit.setText(self.settings['system_message'])
        sys_layout.addWidget(self.system_message_edit)
        
        sys_group.setLayout(sys_layout)
        layout.addWidget(sys_group)
        
        layout.addStretch()
        scroll.setWidget(widget)
        return scroll
        
    def create_chat_panel(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Chat display
        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setFont(QFont("Consolas", 11))
        layout.addWidget(self.chat_display, 1)
        
        # Input area
        input_layout = QHBoxLayout()
        
        self.chat_input = QTextEdit()
        self.chat_input.setMaximumHeight(80)
        self.chat_input.setPlaceholderText("Type your message here... (Ctrl+Enter to send)")
        input_layout.addWidget(self.chat_input, 1)
        
        btn_layout = QVBoxLayout()
        
        self.send_btn = QPushButton("📤 Send")
        self.send_btn.setMinimumHeight(35)
        self.send_btn.clicked.connect(self.send_message)
        btn_layout.addWidget(self.send_btn)
        
        self.search_only_btn = QPushButton("🔍 Search Only")
        self.search_only_btn.setMinimumHeight(35)
        self.search_only_btn.clicked.connect(self.search_only)
        btn_layout.addWidget(self.search_only_btn)
        
        input_layout.addLayout(btn_layout)
        layout.addLayout(input_layout)
        
        # Quick actions
        quick_layout = QHBoxLayout()
        
        self.stop_btn = QPushButton("⏹️ Stop")
        self.stop_btn.clicked.connect(self.stop_generation)
        self.stop_btn.setEnabled(False)
        quick_layout.addWidget(self.stop_btn)
        
        self.read_btn = QPushButton("🔊 Read Last")
        self.read_btn.setEnabled(False)
        self.read_btn.clicked.connect(self.read_last_response)
        quick_layout.addWidget(self.read_btn)
        
        quick_layout.addStretch()
        layout.addLayout(quick_layout)
        
        return widget
        
    def create_context_panel(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Tabs for different views
        tabs = QTabWidget()
        
        # Context tab
        context_tab = QWidget()
        context_layout = QVBoxLayout(context_tab)
        
        self.context_display = QTextEdit()
        self.context_display.setReadOnly(True)
        self.context_display.setFont(QFont("Consolas", 10))
        context_layout.addWidget(self.context_display)
        
        tabs.addTab(context_tab, "📄 Context")
        
        # Direct Search tab
        search_tab = QWidget()
        search_layout = QVBoxLayout(search_tab)
        
        search_input_layout = QHBoxLayout()
        self.direct_search_input = QLineEdit()
        self.direct_search_input.setPlaceholderText("Direct ChromaDB search...")
        self.direct_search_input.returnPressed.connect(self.direct_chromadb_search)
        search_input_layout.addWidget(self.direct_search_input)
        
        self.direct_search_btn = QPushButton("🔍")
        self.direct_search_btn.clicked.connect(self.direct_chromadb_search)
        search_input_layout.addWidget(self.direct_search_btn)
        
        search_layout.addLayout(search_input_layout)

        # Toolbar for sort/filter/top-k
        toolbar_layout = QHBoxLayout()
        toolbar_layout.addWidget(QLabel("Sort:"))
        self.direct_sort_combo = QComboBox()
        self.direct_sort_combo.addItems(["Distance ↑", "Distance ↓", "File A→Z"])
        self.direct_sort_combo.currentIndexChanged.connect(self.apply_direct_search_view)
        toolbar_layout.addWidget(self.direct_sort_combo)

        toolbar_layout.addWidget(QLabel("Filter:"))
        self.direct_filter_input = QLineEdit()
        self.direct_filter_input.setPlaceholderText("Filter by file/snippet...")
        self.direct_filter_input.textChanged.connect(self.invalidate_direct_results)
        self.collection_combo.currentTextChanged.connect(self._clear_chroma_selection)
        self.chromadb_path_edit.textChanged.connect(self._clear_chroma_selection)
        toolbar_layout.addWidget(self.direct_filter_input)

        toolbar_layout.addWidget(QLabel("Top K:"))
        self.direct_topk_spin = QSpinBox()
        self.direct_topk_spin.setRange(1, 100)
        self.direct_topk_spin.setValue(int(self.settings.get("top_k", 5)))
        toolbar_layout.addWidget(self.direct_topk_spin)

        toolbar_layout.addWidget(QLabel("Mode:"))
        self.direct_mode_combo = QComboBox()
        self.direct_mode_combo.addItems(["Hybrid", "Phrase"])
        self.direct_mode_combo.setCurrentText(self.settings.get("direct_search_mode", "hybrid").capitalize())
        toolbar_layout.addWidget(self.direct_mode_combo)

        toolbar_layout.addWidget(QLabel("α"))
        self.direct_alpha_spin = QDoubleSpinBox()
        self.direct_alpha_spin.setRange(0, 1)
        self.direct_alpha_spin.setSingleStep(0.05)
        self.direct_alpha_spin.setValue(float(self.settings.get("hybrid_alpha", self.settings.get("alpha", 0.5))))
        toolbar_layout.addWidget(self.direct_alpha_spin)

        toolbar_layout.addWidget(QLabel("β"))
        self.direct_beta_spin = QDoubleSpinBox()
        self.direct_beta_spin.setRange(0, 1)
        self.direct_beta_spin.setSingleStep(0.05)
        self.direct_beta_spin.setValue(float(self.settings.get("hybrid_beta", self.settings.get("beta", 0.3))))
        toolbar_layout.addWidget(self.direct_beta_spin)

        toolbar_layout.addWidget(QLabel("γ"))
        self.direct_gamma_spin = QDoubleSpinBox()
        self.direct_gamma_spin.setRange(0, 1)
        self.direct_gamma_spin.setSingleStep(0.05)
        self.direct_gamma_spin.setValue(float(self.settings.get("hybrid_gamma", self.settings.get("gamma", 0.2))))
        toolbar_layout.addWidget(self.direct_gamma_spin)

        toolbar_layout.addWidget(QLabel("δ"))
        self.direct_delta_spin = QDoubleSpinBox()
        self.direct_delta_spin.setRange(0, 1)
        self.direct_delta_spin.setSingleStep(0.05)
        self.direct_delta_spin.setValue(float(self.settings.get("hybrid_delta", self.settings.get("gamma", 0.2))))
        toolbar_layout.addWidget(self.direct_delta_spin)

        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(lambda: self.search_results_list.clear())
        toolbar_layout.addWidget(clear_btn)

        toolbar_layout.addStretch()
        search_layout.addLayout(toolbar_layout)
        
        self.search_results_list = QListWidget()
        self.search_results_list.setWordWrap(True)
        self.search_results_list.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.search_results_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.search_results_list.itemDoubleClicked.connect(self.open_search_result_file)
        search_layout.addWidget(self.search_results_list)
        
        tabs.addTab(search_tab, "🔎 Direct Search")
        
        # Collection Browser tab
        browser_tab = QWidget()
        browser_layout = QVBoxLayout(browser_tab)
        
        browser_controls = QHBoxLayout()
        self.browse_count_spin = QSpinBox()
        self.browse_count_spin.setRange(10, 500)
        self.browse_count_spin.setValue(50)
        browser_controls.addWidget(QLabel("Count:"))
        browser_controls.addWidget(self.browse_count_spin)
        
        browse_btn = QPushButton("📂 Browse Collection")
        browse_btn.clicked.connect(self.browse_collection)
        browser_controls.addWidget(browse_btn)
        browser_controls.addStretch()
        
        browser_layout.addLayout(browser_controls)
        
        self.collection_tree = QTreeWidget()
        self.collection_tree.setHeaderLabels(["File Name", "ID", "Info"])
        self.collection_tree.itemDoubleClicked.connect(self.show_collection_item)
        browser_layout.addWidget(self.collection_tree)
        
        tabs.addTab(browser_tab, "📁 Collection Browser")
        
        # Stats tab
        stats_tab = QWidget()
        stats_layout = QVBoxLayout(stats_tab)
        
        self.stats_display = QTextEdit()
        self.stats_display.setReadOnly(True)
        stats_layout.addWidget(self.stats_display)
        
        refresh_stats_btn = QPushButton("🔄 Refresh Stats")
        refresh_stats_btn.clicked.connect(self.refresh_stats)
        stats_layout.addWidget(refresh_stats_btn)
        
        tabs.addTab(stats_tab, "📊 Stats")
        
        layout.addWidget(tabs)
        return widget
    
    # =========================================================================
    # SETTINGS MANAGEMENT
    # =========================================================================
    
    def update_settings_from_ui(self):
        GUI_settings.update_settings_from_ui(self, self.settings)
        
    def save_settings(self):
        GUI_settings.save_settings(self, self.settings)
            
    def load_settings(self):
        GUI_settings.load_settings(self, self.settings)
        self.enter_to_send_checkbox.setChecked(self.settings.get("enter_to_send", False))
        self.update_chat_input_placeholder()
        # Discovery is scoped to the selected provider.  A failure leaves the
        # saved id visible and is reported distinctly by ModelLoadingMixin.
        self.load_generation_models(
            provider=self.settings.get("generation_provider", "groq")
        )
    
    
    # =========================================================================
    # CONTEXT RETRIEVAL (Main thread - ChromaDB not thread-safe)
    # =========================================================================
    
    def get_relevant_context_hybrid(self, user_input):
        """Get relevant context using hybrid search - runs in main thread"""
        settings = self.settings.copy()
        if self.collection is not None:
            settings["collection_id"] = str(self.collection.id)
            settings["chroma_file_identity"] = self.collection.file_identity
        return GUI_context.get_relevant_context_hybrid(settings, user_input)
    
    def rewrite_input_and_generate_synonyms(self, user_input):
        """Rewrite query and generate synonyms using Groq"""
        return GUI_context.rewrite_input_and_generate_synonyms(self.settings, user_input)

    # =========================================================================
    # SELF-TEST: DIRECT SEARCH
    # =========================================================================
    def maybe_start_direct_search_self_test(self):
        """Kick off a periodic direct-search self-test after DB is ready."""
        if not self.self_test_enabled:
            return

        if not self.collection:
            print("[SelfTest] Collection not ready; retrying in 1s", flush=True)
            QTimer.singleShot(1000, self.maybe_start_direct_search_self_test)
            return

        if self._self_test_running:
            print("[SelfTest] Already running; skipping re-start", flush=True)
            return

        print(
            "[SelfTest] Starting periodic direct search self-test; query=%r interval_ms=%s"
            % (self.self_test_query, self.self_test_interval_ms),
            flush=True,
        )
        self._self_test_running = True
        self.run_direct_search_self_test()

    def run_direct_search_self_test(self):
        """Perform one direct search and reschedule if still enabled."""
        if not self._self_test_running:
            return
        if not self.collection:
            print("[SelfTest] No collection available; stopping self-test", flush=True)
            self._self_test_running = False
            return

        # Put the test query into the input box so UI reflects it
        self.direct_search_input.setText(self.self_test_query)
        print("[SelfTest] Triggering direct search with query=%r" % self.self_test_query, flush=True)
        try:
            self.direct_chromadb_search()
        except Exception as e:
            import traceback as _tb

            print("[SelfTest] direct_chromadb_search raised: %s" % e, flush=True)
            _tb.print_exc()

        # Schedule next run
        QTimer.singleShot(self.self_test_interval_ms, self.run_direct_search_self_test)

    def closeEvent(self, event):
        """Properly clean up threads before closing"""
        print("[closeEvent] Waiting for threads to finish...")
        self.save_window_state()
        
        # Stop self-test timer if running
        if getattr(self, "_self_test_running", False):
            self._self_test_running = False
            print("[closeEvent] Self-test loop flagged to stop")

        # Stop and wait for chat worker
        if self.chat_worker and self.chat_worker.isRunning():
            print("[closeEvent] Cancelling ChatWorker cooperatively")
            if hasattr(self.chat_worker, "request_cancel"):
                self.chat_worker.request_cancel()
            self.chat_worker.wait(2000)
        
        self.tts_enabled = False
        self._tts_sentences.clear()
        # Wait for TTS workers
        for worker in self.tts_workers[:]:  # Copy list to avoid modification during iteration
            if worker.isRunning():
                print("[closeEvent] Waiting for TTS worker")
                worker.wait(1000)
            worker.deleteLater()
        self.tts_workers.clear()
        
        print("[closeEvent] Cleanup done, closing window")
        event.accept()
        
    def stop_generation(self):
        if self.chat_worker and self.chat_worker.isRunning():
            if self.chat_worker.request_cancel():
                self.stop_btn.setEnabled(False)
                self.statusBar.showMessage("Cancellation requested.")
            
    def append_message(self, sender, message, color, start_only=False):
        timestamp = datetime.now().strftime("%H:%M")
        
        sender = escape(sender)
        message = escape(message).replace("\n", "<br>")

        if start_only:
            html = f'<p style="margin: 5px 0;"><span style="color: {color}; font-weight: bold;">[{timestamp}] {sender}:</span> '
        else:
            html = f'<p style="margin: 5px 0;"><span style="color: {color}; font-weight: bold;">[{timestamp}] {sender}:</span> {message}</p>'
        
        self.chat_display.append(html)
        self.chat_display.ensureCursorVisible()
        
    def clear_chat(self):
        reply = QMessageBox.question(
            self, "Clear Chat",
            "Are you sure you want to clear the chat history?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.chat_display.clear()
            self.conversation_history.clear()
            self.context_display.clear()
            self.statusBar.showMessage("Chat cleared", 3000)
            
    def export_chat(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export Chat",
            f"chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
            "HTML Files (*.html);;Text Files (*.txt);;JSON Files (*.json)"
        )
        if filename:
            try:
                if filename.endswith('.json'):
                    with open(filename, 'w', encoding='utf-8') as f:
                        json.dump(self.conversation_history, f, indent=2)
                elif filename.endswith('.html'):
                    with open(filename, 'w', encoding='utf-8') as f:
                        f.write(self.chat_display.toHtml())
                else:
                    with open(filename, 'w', encoding='utf-8') as f:
                        f.write(self.chat_display.toPlainText())
                        
                self.statusBar.showMessage(f"Chat exported to {filename}", 5000)
            except Exception as e:
                QMessageBox.warning(self, "Export Error", f"Failed to export: {e}")
                
    def read_last_response(self):
        if not self.tts_enabled:
            return
        for msg in reversed(self.conversation_history):
            if msg["role"] == "assistant" and msg["content"].strip():
                self._tts_sentences = [msg["content"][:500]]
                self._play_next_tts_sentence()
                break

    # =========================================================================
    # COLLECTION BROWSER
    # =========================================================================
    
    def browse_collection(self):
        if not self.collection:
            return
            
        self.collection_tree.clear()
        count = self.browse_count_spin.value()
        
        try:
            results = self.collection.get(
                limit=count,
                include=["metadatas", "documents"]
            )
            
            # Group by file
            files = {}
            for id_, meta, doc in zip(results['ids'], results['metadatas'], results['documents']):
                fn = (meta or {}).get('file_name', 'Unknown')
                if fn not in files:
                    files[fn] = []
                files[fn].append({'id': id_, 'meta': meta, 'doc': doc})
            
            for fn, items in files.items():
                parent = QTreeWidgetItem([fn, "", f"{len(items)} chunks"])
                self.collection_tree.addTopLevelItem(parent)
                
                for item in items:
                    child = QTreeWidgetItem([
                        (item['doc'] or '')[:50] + "...",
                        item['id'],
                        ""
                    ])
                    child.setData(0, Qt.UserRole, item)
                    parent.addChild(child)
                    
            self.statusBar.showMessage(f"Loaded {len(results['ids'])} items from {len(files)} files", 3000)
            
        except ChromaAccessError as error:
            self._clear_chroma_selection()
            self._show_access_error(error, show_errors=True)
            
    def show_collection_item(self, item, column):
        data = item.data(0, Qt.UserRole)
        if data:
            detail = f"""
ID: {data['id']}

--- Document Content ---
{data['doc']}

--- Metadata ---
{json.dumps(data['meta'], indent=2, default=str)}
"""
            QMessageBox.information(self, "Document Details", detail)
    
    # =========================================================================
    # THEME & UI
    # =========================================================================
    
    def toggle_theme(self):
        self.is_dark_theme = not self.is_dark_theme
        if self.is_dark_theme:
            self.apply_dark_theme()
        else:
            self.apply_light_theme()
            
    def apply_dark_theme(self):
        GUI_theme.apply_dark_theme(self)
        
    def apply_light_theme(self):
        GUI_theme.apply_light_theme(self)
        
    def toggle_tts(self, checked):
        self.tts_enabled = checked
        self.read_btn.setEnabled(checked)
        if not checked:
            self._tts_sentences.clear()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and self.chat_input.hasFocus():
            mods = event.modifiers()
            enter_to_send = self.settings.get("enter_to_send", False)
            if mods & Qt.ShiftModifier:
                return super().keyPressEvent(event)
            if mods & Qt.ControlModifier:
                self.send_message()
                return
            if enter_to_send:
                self.send_message()
                return
        super().keyPressEvent(event)

    def update_chat_input_placeholder(self):
        if getattr(self, "enter_to_send_checkbox", None) and self.enter_to_send_checkbox.isChecked():
            self.chat_input.setPlaceholderText("Type your message here... (Enter to send, Shift+Enter for newline)")
            self.settings["enter_to_send"] = True
        else:
            self.chat_input.setPlaceholderText("Type your message here... (Ctrl+Enter to send)")
            self.settings["enter_to_send"] = False

    def restore_window_state(self):
        geometry = self.qsettings.value("window/geometry")
        if geometry:
            self.restoreGeometry(geometry)
        splitter_sizes = self.qsettings.value("window/splitter_sizes")
        if splitter_sizes and hasattr(self, "main_splitter"):
            try:
                sizes = [int(x) for x in splitter_sizes]
                if sizes:
                    self.main_splitter.setSizes(sizes)
            except Exception:
                pass

    def save_window_state(self):
        self.qsettings.setValue("window/geometry", self.saveGeometry())
        if hasattr(self, "main_splitter"):
            self.qsettings.setValue("window/splitter_sizes", self.main_splitter.sizes())

    def update_connection_status(self, text, color):
        if getattr(self, "connection_status_label", None):
            self.connection_status_label.setText(text)
            self.connection_status_label.setStyleSheet(f"color: {color}; margin-left: 8px;")

    def set_progress_stage(self, stage):
        """
        Determinate progress feedback across chat workflow.
        Stages: context -> llm -> streaming -> done/error.
        """
        stage_values = {
            "context": (15, "Retrieving context…"),
            "llm": (45, "Calling LLM…"),
            "streaming": (80, "Streaming response…"),
            "done": (100, "Ready"),
            "error": (0, "Error"),
        }

        value, message = stage_values.get(stage, (0, "Ready"))
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(value)
        self.progress_bar.setVisible(stage not in ("done", "idle"))
        if stage == "done":
            # brief show of completion then hide
            QTimer.singleShot(300, lambda: self.progress_bar.setVisible(False))
        self.statusBar.showMessage(message, 3000 if stage in ("done", "error") else 0)

    def reset_progress(self):
        self.progress_bar.setVisible(False)
        self.progress_bar.setValue(0)


# ============================================================================
# MAIN
# ============================================================================

def main():
    try:
        print("Starting app...")
        app = QApplication(sys.argv)
        print("QApplication created")
        app.setStyle('Fusion')
        print("Creating window...")
        window = RAGChatGUI()
        print("Window created, showing...")
        window.show()
        print("Window shown, loading models; Chroma stays disconnected until explicitly selected...")
        # Loading provider catalogues is independent from an existing local corpus.
        QTimer.singleShot(100, window.load_groq_models)
        QTimer.singleShot(200, window.load_ollama_models)
        print("Entering event loop...")
        sys.exit(app.exec_())
    except Exception as e:
        import traceback
        print("=" * 50)
        print("ERROR OCCURRED:")
        print("=" * 50)
        traceback.print_exc()
        print("=" * 50)
        input("Press Enter to exit...")


if __name__ == "__main__":
    main()
