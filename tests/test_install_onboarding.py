import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
OFFLINE_COMMANDS = (
    "groq_lama_chromadb_RAG_ETTS.py",
    "streamlit_groq_lama_chromadb_RAG_ETTS.py",
)


def run_python(tmp_path, *args, **settings):
    env = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("EASY_RAG_", "GROQ_", "OLLAMA_", "NLTK_"))
    }
    env.update(settings)
    env.update(PYTHON_DOTENV_DISABLED="1", PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    return subprocess.run(
        [sys.executable, *map(str, args)], cwd=tmp_path, env=env,
        capture_output=True, encoding="utf-8", errors="replace", timeout=90,
    )


def assert_success(result):
    assert result.returncode == 0, result.stdout + result.stderr


def test_csv_import_and_both_offline_cli_commands(tmp_path):
    csv_path = tmp_path / "onboarding.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "text", "file_name", "modification_time", "embedding"])
        writer.writerow(["fixture", "onboarding lighthouse", "synthetic.html", 1, "[1,0,0]"])
    provenance = {
        "schema_version": 1,
        "embedding_model": "mxbai-embed-large",
        "dimensions": 3,
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    sidecar = csv_path.with_suffix(".csv.provenance.json")
    sidecar.write_text(json.dumps(provenance), encoding="utf-8")
    settings = dict(EASY_RAG_CHROMA_DIR=str(tmp_path / "explicit-store"),
                    EASY_RAG_CHROMA_COLLECTION="onboarding_docs")
    importer = ROOT / "Text_embeddings_to_chromadb_python.py"

    failed = run_python(tmp_path, importer, tmp_path / "missing.csv", **settings)
    assert failed.returncode != 0
    assert not (tmp_path / "explicit-store").exists()

    assert_success(run_python(tmp_path, importer, csv_path, **settings))
    for entrypoint in OFFLINE_COMMANDS:
        result = run_python(tmp_path, ROOT / entrypoint, "--offline-search", "onboarding lighthouse", **settings)
        assert_success(result)
        assert "onboarding lighthouse" in result.stdout
        assert "synthetic.html" in result.stdout
    assert not (tmp_path / "chroma").exists()
    qt_probe = """
import os
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QApplication
from rag_gui import RAGChatGUI

QSettings.setDefaultFormat(QSettings.IniFormat)
for scope in (QSettings.UserScope, QSettings.SystemScope):
    QSettings.setPath(QSettings.IniFormat, scope, os.getcwd())

app = QApplication([])
window = RAGChatGUI()
assert window.collection is None
window.chromadb_path_edit.setText(os.environ['EASY_RAG_CHROMA_DIR'])
window.collection_combo.setCurrentText(os.environ['EASY_RAG_CHROMA_COLLECTION'])
window.connect_chromadb(show_errors=False)
assert window.collection.name == 'onboarding_docs'
window.chat_input.setPlainText('onboarding lighthouse')
window.search_only_btn.click()
assert 'onboarding lighthouse' in window.context_display.toPlainText()
assert window._last_offline_search_sources[0]['metadata']['file_name'] == 'synthetic.html'
assert window.chat_worker is None
window.close()
"""
    assert_success(run_python(tmp_path, "-c", qt_probe, QT_QPA_PLATFORM="offscreen", **settings))


def test_watcher_indexes_html_without_legacy_dependencies(tmp_path):
    source = tmp_path / "synthetic.html"
    source.write_text("<html><body>watchtower onboarding</body></html>", encoding="utf-8")
    code = """
import builtins
import monitor_file_changes_update_chromaDB as watcher

original_import = builtins.__import__

def checked_import(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'tkinter', 'nltk'}:
        raise AssertionError(f'Unexpected watcher dependency: {name}')
    return original_import(name, *args, **kwargs)

builtins.__import__ = checked_import
watcher.ollama.embeddings = lambda **kwargs: {'embedding': [1.0, 0.0, 0.0]}
watcher.scan_initial_files('.', watcher.FileChangeHandler('.', 'scratch-vault.json'))
"""
    settings = dict(EASY_RAG_CHROMA_DIR=str(tmp_path / "watcher-store"),
                    EASY_RAG_CHROMA_COLLECTION="onboarding_watch")
    assert_success(run_python(tmp_path, "-c", code, **settings))
    result = run_python(tmp_path, ROOT / OFFLINE_COMMANDS[0], "--offline-search", "watchtower onboarding", **settings)
    assert_success(result)
    assert "watchtower onboarding" in result.stdout
    assert "synthetic.html" in result.stdout


@pytest.mark.parametrize("explicit", [False, True])
def test_watcher_requires_explicit_existing_folder(tmp_path, explicit):
    code = """
import sys
import monitor_file_changes_update_chromaDB as watcher

def unexpected_scan(*args):
    raise AssertionError('Watcher started a scan without an existing selection')

watcher.monitor_folder = unexpected_scan
sys.exit(watcher.main())
"""
    settings = {"EASY_RAG_MONITOR_DIR": str(tmp_path / "missing")} if explicit else {}
    result = run_python(tmp_path, "-c", code, **settings)
    assert result.returncode != 0
    assert "EASY_RAG_MONITOR_DIR" in result.stderr
    assert not (tmp_path / "chroma").exists()


def test_offline_import_does_not_create_asyncio_loop(tmp_path):
    code = """
import asyncio

def unexpected_loop(*args, **kwargs):
    raise AssertionError('Application opened an asyncio loop on import')

asyncio.get_event_loop_policy().new_event_loop = unexpected_loop
import groq_lama_chromadb_RAG_ETTS
import rag_gui
"""
    assert_success(run_python(tmp_path, "-c", code))


def test_vault_reports_missing_punkt_without_network(tmp_path):
    code = """
import nltk
import Vault_json_creation_from_HTMLs as vault

def unexpected_download(*args, **kwargs):
    raise AssertionError('Vault attempted to download language data')

nltk.download = unexpected_download
vault.main()
"""
    result = run_python(
        tmp_path, "-c", code, EASY_RAG_NLTK_DATA=str(tmp_path / "empty-nltk-data"),
        EASY_RAG_VAULT_SOURCE_DIR=str(tmp_path),
    )
    assert result.returncode != 0
    assert "punkt_tab" in result.stderr
    assert "EASY_RAG_NLTK_DATA" in result.stderr
    assert not (tmp_path / "vault.json").exists()


def test_vault_loads_punkt_from_only_its_configured_directory(tmp_path):
    asset = tmp_path / "explicit-asset"
    english = asset / "tokenizers" / "punkt_tab" / "english"
    english.mkdir(parents=True)
    for filename in ("collocations.tab", "sent_starters.txt", "ortho_context.tab"):
        (english / filename).write_text("", encoding="utf-8")
    (english / "abbrev_types.txt").write_bytes(b"dr\n")
    code = """
import os
from pathlib import Path
import nltk
from nltk import pathsec
from Vault_json_creation_from_HTMLs import _get_sentence_tokenizer

def unexpected_download(*args, **kwargs):
    raise AssertionError('Vault attempted to download language data')

nltk.download = unexpected_download
nltk.data.path.clear()
# Model Linux's shared system temp on hosts with a private one.
pathsec.is_private_dir = lambda _: False
pathsec.ENFORCE = True
assert 'NLTK_DATA' not in os.environ
tokenizer = _get_sentence_tokenizer()
assert tokenizer.tokenize('Dr. Example stays together. Next sentence.') == [
    'Dr. Example stays together.', 'Next sentence.',
]
assert nltk.data.path == []
assert 'NLTK_DATA' not in os.environ
(Path(os.environ['EASY_RAG_NLTK_DATA']) / 'tokenizers/punkt_tab/english/collocations.tab').unlink()
try:
    _get_sentence_tokenizer()
except RuntimeError as error:
    assert 'could not load punkt_tab/english' in str(error)
else:
    raise AssertionError('Vault accepted an incomplete corpus')
assert nltk.data.path == []
"""
    assert_success(run_python(tmp_path, "-c", code, EASY_RAG_NLTK_DATA=str(asset)))
