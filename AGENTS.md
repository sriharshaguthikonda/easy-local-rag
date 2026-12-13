# Easy Local RAG agent entry point

Implement maintained Chroma changes on the
`GUI-BM25-hyb-kkro-tkn-lmt-synms-mon-chngs-streamlit-chromadb-docs` branch. The [canonical issue ledger](https://github.com/sriharshaguthikonda/easy-local-rag/blob/main/docs/issues/README.md)
lives on main. Check the active slot and the [open issues](https://github.com/sriharshaguthikonda/easy-local-rag/issues)
before starting work.

## Maintained commands

Follow the [setup guide](docs/setup.md) for Windows and Linux. Install only the
extras you use. From the checkout, run:

| Profile | Command |
| --- | --- |
| Base | `uv run --no-sync python groq_lama_chromadb_RAG_ETTS.py --offline-search "query"` |
| Base | `uv run --no-sync python streamlit_groq_lama_chromadb_RAG_ETTS.py --offline-search "query"` |
| `streamlit` | `uv run --no-sync python -m streamlit run streamlit_app.py` |
| `desktop` | `uv run --no-sync python rag_gui.py` |
| `ingest` | `uv run --no-sync python Text_embeddings_to_chromadb_python.py path/to/vectors.csv` |
| `ingest` | `uv run --no-sync python monitor_file_changes_update_chromaDB.py` |
| `ingest` | `uv run --no-sync python Vault_json_creation_from_HTMLs.py` |

The HTML watcher requires an explicit source directory. The CSV importer requires
a checksum-matched provenance sidecar. Keep the embedding-model contract and
guarded Chroma readers and writers intact. Collection vectors come from
`include=["embeddings"]`. Filename and modification time are document metadata.

`GUI_*.py` and `context_retrieval.py` are implementation modules. Legacy
`localrag.py`, the email CLI, the viewer gitlink, the Milvus, embedding and
chunking demos, and old launchers are outside the supported setup.

## Verification

- `uv sync --python 3.11 --locked --no-build --all-extras --group dev`
- `uv pip check`
- `uv run --no-sync python -m pytest tests -q`
- `uv run --no-sync python -m py_compile streamlit_app.py rag_gui.py GUI_direct_search.py`
- `gh issue list --repo sriharshaguthikonda/easy-local-rag --state open`

Use synthetic stores for native smoke tests. Follow the current
[credential-history remediation issue](https://github.com/sriharshaguthikonda/easy-local-rag/issues/2)
before any production use. Keep `.env`, credentials, `.venv`, local Chroma
data, generated vaults, logs and Python bytecode out of Git.

## Derived lexical cache

The maintained Chroma lexical cache is derived state, outside the Chroma
directory. It indexes document text, so treat it as local corpus data. Its
location, deletion procedure and privacy-safe benchmark commands are in
[`docs/lexical-index.md`](docs/lexical-index.md). Do not add it, timing output,
or real-store receipts to Git.

## Delegation for live ingestion and MCP

Use a local-only parent with one native Z Code Strata Qwen specialist at
a time. Use the highest reasoning setting qualified for that route and an
explicit wall deadline. Preserve the single-model queue. Count child
inference, artifact acceptance, parent handoff and model restoration
separately. Check partial files and provider receipts before one narrowed
retry. Only sanitized public briefs can leave the machine.

| Responsibility | Owner |
| --- | --- |
| Format inventory and prior art | Local research specialists, aggregate counts only |
| File policy, scanning, launcher, tests | Local Python, Windows and test specialists in isolated workspaces |
| Privacy and storage review | Local security specialist, then independent Ornith review |
| Activation, live data access, verification, recovery and Git | Supervising operator |

Workers do not delegate, write Git state, enable services, change live
configuration or write production data. Keep source files, private paths,
model conversations, health state and evidence receipts outside Git. Record
why any supervisor implementation was necessary. Validate against a
disposable store before enabling the [live monitor](docs/live-monitor.md).
