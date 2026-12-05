# easy-local-rag

For the maintained Chroma lexical cache, including deletion, data handling and
benchmark commands for synthetic data and disposable Chroma copies, see
[docs/lexical-index.md](docs/lexical-index.md).

Compare the maintained rankers on judged queries with the
[retrieval relevance benchmark](docs/retrieval-evaluation.md).

`easy-local-rag` is a local Chroma retrieval application. The maintained setup
supports two guarded offline-search terminals, a PyQt desktop client, a
Streamlit client, deterministic document sync, CSV ingestion, an explicit
HTML watcher, and a standalone
HTML-to-vault writer. A fresh install does not download a model, dataset, or
credential and does not enroll a production provider.

## Maintained quick start

The complete, reproducible setup—including pinned `uv`, Windows and Ubuntu
commands, profiles, a checksum-verified synthetic CSV, Qt prerequisites,
offline verification, watcher, vault, and optional LM Studio notes—is in
[docs/setup.md](docs/setup.md).

The short form is:

```text
# Windows: use the isolated bootstrap shown in docs/setup.md.
# Ubuntu 24.04 x86_64: use the PEP 668-safe bootstrap shown in docs/setup.md.
uv sync --python 3.11 --locked --no-build
```

For a local-only smoke test, set `EASY_RAG_CHROMA_DIR` and
`EASY_RAG_CHROMA_COLLECTION` to one scratch store and collection, then follow
the synthetic CSV walkthrough. It runs both guarded terminals with
`--offline-search`, and does not initialize Groq or Ollama. The Qt client uses
an explicit Chroma directory/collection selection; Streamlit starts on
`127.0.0.1`, with usage statistics disabled, and begins in Offline search mode.

## Maintained entry points

- `groq_lama_chromadb_RAG_ETTS.py --offline-search QUERY` — guarded CLI terminal;
  provider modes require an explicitly configured, reviewed deployment.
- `streamlit_groq_lama_chromadb_RAG_ETTS.py --offline-search QUERY` — guarded
  Streamlit backend terminal.
- `rag_gui.py` — PyQt client; choose an existing store and collection, then use
  **Search Only** for provider-free retrieval.
- `streamlit_app.py` — Streamlit client; starts in **Offline search**. Choose a
  configured provider explicitly to use its catalogue or generate answers.
- `rag_mcp.py --store DIR --collection NAME` — stdio MCP evidence server with a
  single read-only tool for local Chroma retrieval. See [evidence MCP](docs/mcp-evidence.md).
- `chroma_ingest.py` scans and reconciles a document folder with an existing
  collection. See [document sync](docs/setup.md#deterministic-document-sync).
- `Text_embeddings_to_chromadb_python.py CSV` — provenance-checked CSV writer.
- `monitor_file_changes_update_chromaDB.py` — explicit existing-folder HTML
  watcher; set `EASY_RAG_MONITOR_DIR` first.
- `Vault_json_creation_from_HTMLs.py` — explicit local HTML vault builder; set
  `EASY_RAG_VAULT_SOURCE_DIR` and prepare the pinned `punkt_tab` asset first.

`context_retrieval.py`, `GUI_*.py`, and the Streamlit backend helpers are
internal implementation modules. The canonical runtime settings are
`EASY_RAG_CHROMA_DIR` and `EASY_RAG_CHROMA_COLLECTION`; set both together when
sharing a scratch store between clients. The reader and writer retain their
historical fallback collection names when these variables are empty, so an
explicit pair is safest.

## Security boundary

`.env` and `.env.*` are ignored. Use placeholders only and never commit a
credential. Keys found in repository history still require the separate
[#2 rotation and history-remediation work](docs/issues/ISSUE-002-rotate-groq-keys.md);
installation documentation does not close that gate. See the maintained
[request-admission policy](docs/request-admission.md) before enabling any
provider.

## Historical paths

The old unversioned `requirements.txt` and `requirements-dev.txt` are not
supported inputs; use `pyproject.toml` and the hash-bearing `uv.lock`. Docker,
Torch-heavy embedding demos, Milvus, PostgreSQL, old Windows launchers,
email/legacy Ollama terminals, backup scripts, data inspection scripts, and the
`chroma-viewer` gitlink are outside the supported setup. Use the guarded
terminals in place of `localrag.py` and `localrag_no_rewrite.py`, and the Qt or
Streamlit source view to inspect search results. The optional `lmstudio_runtime/`
has its own Node 22/npm lock and a Windows synthetic-proof path.

The maintained policy and entry-point boundary are recorded in
[docs/decisions/0003-maintained-entry-points.md](docs/decisions/0003-maintained-entry-points.md).
