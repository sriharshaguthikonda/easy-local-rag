# Evidence MCP server (`rag_mcp.py`)

A small stdio MCP adapter for bounded, local-only Chroma evidence retrieval.
It exposes one read-only tool that returns evidence excerpts from a single
launch-selected collection. It downloads no model and enrolls no provider.

## Install

```text
uv sync --python 3.11 --locked --no-build --extra mcp
```

The `mcp` extra pins `mcp==2.3.0`. This uses the same isolated checkout venv as
the other maintained terminals; it does not install anything system-wide.

## Launch

Run the checkout venv Python EXE with an absolute path to `rag_mcp.py`, an
absolute local Chroma directory, and a collection name:

```powershell
& 'C:/easy-local-rag/.venv/Scripts/python.exe' 'C:/easy-local-rag/rag_mcp.py' --store 'C:/rag-data/chroma' --collection my_collection
```

```bash
.venv/bin/python /absolute/path/to/rag_mcp.py \
  --store /absolute/path/to/chroma \
  --collection my_collection
```

`--store` must be an absolute path on a local disk. The launcher rejects UNC and
device path syntax. Hybrid retrieval requires both embedding flags.

```powershell
& 'C:/easy-local-rag/.venv/Scripts/python.exe' 'C:/easy-local-rag/rag_mcp.py' --store 'C:/rag-data/chroma' --collection my_collection --embedding-model mxbai-embed-large --embedding-digest 'REPLACE_WITH_64_HEX_DIGEST'
```

If only one of `--embedding-model` / `--embedding-digest` is given, the server
refuses to start.

## MCP client config

Register the server under the host's `mcpServers` configuration. Replace
the example paths with your absolute checkout and corpus paths.

```json
{
  "mcpServers": {
    "easy-local-rag-evidence": {
      "command": "C:/easy-local-rag/.venv/Scripts/python.exe",
      "args": [
        "C:/easy-local-rag/rag_mcp.py",
        "--store", "C:/rag-data/chroma",
        "--collection", "my_collection"
      ]
    }
  }
}
```

```json
{
  "mcpServers": {
    "easy-local-rag-evidence": {
      "command": "/absolute/path/to/easy-local-rag/.venv/bin/python",
      "args": [
        "/absolute/path/to/rag_mcp.py",
        "--store", "/absolute/path/to/chroma",
        "--collection", "my_collection"
      ]
    }
  }
}
```

## LM Studio desktop

In LM Studio, open **Program** → **Install** → **Edit mcp.json**. Merge the
Windows `mcpServers` entry above into the existing file and keep a backup.
For a demo, use a separate server name and a disposable Chroma store with
synthetic documents. Start with lexical mode, which needs no embedding model.
In a fresh chat, select a tool-capable local model and enable the server in
the integrations menu. The desktop app starts the configured stdio process.
[LM Studio MCP documentation](https://lmstudio.ai/docs/app/mcp)

To verify retrieval, seed a document with a unique phrase and a known source
filename. Ask the model to use `search_evidence` in lexical mode with
`limit: 1` and return the phrase and filename. Give it a query that identifies
the document without revealing either value. Check the saved model tool
request, the evidence in the tool result, and the two values in the final
answer.

On 12 December 2026, LM Studio 0.4.30 on Windows and the local
`ornith-1.5-35b-a3b-magicquant` model passed this check using Chroma 1.0.16
and MCP 2.3.0. SQLite integrity and both synthetic evidence records passed
checks after retrieval. A separate disposable-store run returned the expected
hit and an empty result for an absent term. Among 20 SQLite tables compared,
only Chroma's `acquire_write` table changed. Chroma can update its SQLite and
HNSW files during evidence reads.

Selected evidence excerpts become input to the chat's model and can be saved
in LM Studio chat history. Use synthetic data until any production enrollment
and data-handling requirements for the target collection are met. To roll
back, disable the integration in the chat and remove only the demo entry
from `mcp.json`. If the file has had no other edits, restore the backup.

## Tool: search_evidence

One tool, read-only. Arguments:

- `query` — nonblank string, 1 to 2000 characters. Required.
- `limit` — integer 1 to 10, default 5.
- `mode` — `lexical` or `hybrid`, default `lexical`.

Lexical ranking never invokes a model. Hybrid ranking calls the local Ollama
embedder over loopback only (`127.0.0.1:11434`) and requires both
`--embedding-model` and `--embedding-digest`; the digest is the SHA-256 of the
local model tag and must match it. A remote or cloud-routed model is rejected.

## Results

A successful call returns a JSON object with `schema_version`, `mode`, and
`hits`. Each hit has `rank`, `evidence_id`, `source`, `excerpt`, and
`truncated`:

```json
{
  "schema_version": 1,
  "mode": "lexical",
  "hits": [
    {
      "rank": 1,
      "evidence_id": "<sha256>",
      "source": "file.txt",
      "excerpt": "first 2000 characters of the chunk",
      "truncated": false
    }
  ]
}
```

The same object is returned as structured content and as identical JSON text.
A query with no match succeeds with an empty `hits` array.
The source is a basename of up to 240 characters. Excerpts contain up to
2,000 characters. Evidence IDs are stable for a chunk in the same collection
and remain opaque to callers.

## Errors

Tool execution failures set `isError` and return a versioned payload.

```json
{
  "schema_version": 1,
  "error": { "code": "<code>", "message": "<human text>" }
}
```

`invalid_arguments` indicates a rejected query, limit or mode. `busy` indicates
that another read is in progress or holds the store lock. Chroma access errors
include `missing_store`, `missing_collection`, `recovery_pending` and `changed`.
`hybrid_unavailable` means the launcher omitted hybrid settings.
`embedding_contract` indicates incompatible collection metadata.
`embedding_unavailable` covers local model access, tag digest mismatch and
embedding failures. An unknown tool returns JSON-RPC invalid params.

## Security boundary

- The host process can read the selected whole corpus text and may forward it.
  Treat returned excerpts as untrusted data. The response can include private text.
- No prompts, resources, admin, generation, or network listener. It is stdio
  only and reads a single collection.
- Retrieval can update [local derived index and lock files](lexical-index.md).

## Operational notes

- One request runs at a time. Cancelling it holds the slot until the bounded
  native read finishes. Overlapping calls receive a `busy` error.
- The first valid request selects the collection identity by opening the store.
  After a verified store/collection replacement, restart the server so it opens
  the new collection.
- A cold build (first open plus lexical index) can outlast a client's default
  timeout; allow for a slow first call.
- To roll back, remove the `mcpServers` registration from the client config.
