"""Issue #21 contract tests for the local, stdio-only evidence MCP server."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


pytest.importorskip("mcp.server.mcpserver")
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters


ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "rag_mcp.py"


def _server(store, state):
    """Launch the real entry point with all derived state scoped to the fixture."""
    environment = os.environ.copy()
    environment.update({"LOCALAPPDATA": str(state), "XDG_STATE_HOME": str(state)})
    return Client(
        StdioServerParameters(
            command=sys.executable,
            args=[str(ENTRYPOINT), "--store", str(store), "--collection", "evidence"],
            env=environment,
        ),
        read_timeout_seconds=30,
    )


def _payload(result):
    """The structured result and its text fallback must carry identical JSON."""
    structured = result.structured_content
    text = result.content[0].text
    assert text == json.dumps(structured, ensure_ascii=False, separators=(",", ":"))
    return structured


def _error(result, code):
    payload = _payload(result)
    assert payload["schema_version"] == 1
    assert payload["error"]["code"] == code
    assert isinstance(payload["error"]["message"], str) and payload["error"]["message"]
    return payload["error"]["message"]


def test_discovery_is_store_independent_and_errors_are_strict(tmp_path):
    """Discovery must not touch storage; known-tool failures stay static and safe."""
    missing = tmp_path / "absent-store"

    async def exercise():
        async with _server(missing, tmp_path / "state") as client:
            tools = (await client.list_tools()).tools
            assert [tool.name for tool in tools] == ["search_evidence"]
            tool = tools[0]
            assert tool.annotations.read_only_hint is True

            messages = []
            for arguments in (
                {"query": "needle", "limit": True},
                {"query": "needle", "limit": 11},
                {"query": "needle", "unexpected": "field"},
                {"query": "   "},
            ):
                result = await client.call_tool("search_evidence", arguments)
                assert result.is_error is True
                messages.append(_error(result, "invalid_arguments"))
            assert len(set(messages)) == 1

            result = await client.call_tool("search_evidence", {"query": "needle"})
            assert result.is_error is True
            _error(result, "missing_store")

    asyncio.run(exercise())


def test_lexical_evidence_matches_native_search_and_keeps_private_data_private(tmp_path):
    """A real native store proves lexical parity, truncation, and response privacy."""
    store_path = tmp_path / "store"
    raw_id = r"C:\private\raw-chunk-id"
    private_path = str((tmp_path / "private" / "secret-source.txt").resolve())
    long_document = "rareterm " + "x" * 2_100
    seed = r'''
import json
import os
import sys
import chromadb
from chromadb.config import Settings
from offline_search import search_documents

store, raw_id, private_path, long_document = sys.argv[1:]
collection = chromadb.PersistentClient(path=store, settings=Settings(anonymized_telemetry=False)).create_collection(
    "evidence", embedding_function=None, metadata={"embedding_model": "fixture"},
)
collection.add(
    ids=[raw_id, "ordinary-private-id"],
    documents=[long_document, "rareterm smaller evidence"],
    embeddings=[[1.0, 0.0], [0.0, 1.0]],
    metadatas=[
        {"file_name": private_path, "private_metadata": "do-not-disclose"},
        {"file_name": os.path.join(os.path.dirname(private_path), "other.txt"), "private_metadata": "also-private"},
    ],
)
print(json.dumps(search_documents(collection, "rareterm", limit=2), separators=(",", ":")))
'''
    state = tmp_path / "state"
    environment = os.environ.copy()
    environment.update({"LOCALAPPDATA": str(state), "XDG_STATE_HOME": str(state)})
    seeded = subprocess.run(
        [sys.executable, "-c", seed, str(store_path), raw_id, private_path, long_document],
        cwd=ROOT, env=environment, check=True, capture_output=True, text=True, timeout=120,
    )
    expected = json.loads(seeded.stdout)

    async def exercise():
        async with _server(store_path, state) as client:
            result = await client.call_tool(
                "search_evidence", {"query": "rareterm", "limit": 2, "mode": "lexical"},
            )
            assert result.is_error is False
            response = _payload(result)
            assert response["schema_version"] == 1
            assert response["mode"] == "lexical"
            hits = response["hits"]
            assert [hit["rank"] for hit in hits] == list(range(1, len(expected) + 1))
            assert [hit["excerpt"] for hit in hits] == [row["document"][:2_000] for row in expected]
            assert set(hits[0]) == {"rank", "evidence_id", "source", "excerpt", "truncated"}
            assert [hit["source"] for hit in hits] == [
                Path(row["metadata"]["file_name"]).name[:240] for row in expected
            ]
            assert [hit["truncated"] for hit in hits] == [
                len(row["document"]) > 2_000 for row in expected
            ]
            assert all(len(hit["excerpt"]) <= 2_000 for hit in hits)

            rendered = json.dumps(response, ensure_ascii=False)
            for private_value in (raw_id, "ordinary-private-id", private_path, "do-not-disclose", "also-private"):
                assert private_value not in rendered

            empty = await client.call_tool("search_evidence", {"query": "absent-token"})
            assert empty.is_error is False
            assert _payload(empty) == {"schema_version": 1, "mode": "lexical", "hits": []}

    asyncio.run(exercise())
