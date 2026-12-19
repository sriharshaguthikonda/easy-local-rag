"""Issue #21 contract tests for the local, stdio-only evidence MCP server."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


pytest.importorskip("mcp.server.mcpserver")
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters
from mcp.shared.exceptions import MCPError


ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "rag_mcp.py"


def _server(store, state, *options):
    """Launch the real entry point with all derived state scoped to the fixture."""
    environment = os.environ.copy()
    environment.update({"LOCALAPPDATA": str(state), "XDG_STATE_HOME": str(state)})
    return Client(
        StdioServerParameters(
            command=sys.executable,
            args=[str(ENTRYPOINT), "--store", str(store), "--collection", "evidence", *options],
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
                {"query": "needle", "mode": []},
                {"query": "   "},
            ):
                result = await client.call_tool("search_evidence", arguments)
                assert result.is_error is True
                messages.append(_error(result, "invalid_arguments"))
            assert len(set(messages)) == 1

            result = await client.call_tool("search_evidence", {"query": "needle"})
            assert result.is_error is True
            _error(result, "missing_store")
            assert not missing.exists()

            result = await client.call_tool("search_evidence", {"query": "needle", "mode": "hybrid"})
            assert result.is_error
            _error(result, "hybrid_unavailable")

            with pytest.raises(MCPError) as unknown:
                await client.call_tool("private-unknown-tool", {"query": "needle"})
            assert unknown.value.code == -32602
            assert "private-unknown-tool" not in str(unknown.value)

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
    documents=[long_document, "rareterm Caf\u00e9 \u6f22\u5b57 evidence \U0001f984"],
    embeddings=[[1.0, 0.0], [0.0, 1.0]],
    metadatas=[
        {"file_name": private_path, "private_metadata": "do-not-disclose"},
        {"file_name": os.path.join(store, "other", os.path.basename(private_path)), "private_metadata": "also-private"},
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
            assert [hit["source"] for hit in hits] == ["secret-source.txt"] * 2
            expected_references = [
                hashlib.sha256(json.dumps(
                    ["easy-local-rag-evidence-v1", row["collection_id"], row["chunk_id"]],
                    separators=(",", ":"),
                ).encode("utf-8")).hexdigest()
                for row in expected
            ]
            assert [hit["evidence_id"] for hit in hits] == expected_references
            assert len(set(expected_references)) == 2

            for private_value in (raw_id, "ordinary-private-id", private_path, "do-not-disclose", "also-private"):
                assert all(private_value not in str(value) for hit in hits for value in hit.values())

            empty = await client.call_tool("search_evidence", {"query": "absent-token"})
            assert empty.is_error is False
            assert _payload(empty) == {"schema_version": 1, "mode": "lexical", "hits": []}

        async with _server(
            store_path, state, "--embedding-model", "different-model", "--embedding-digest", "0" * 64,
        ) as client:
            repeated = await client.call_tool("search_evidence", {"query": "rareterm", "limit": 2})
            assert _payload(repeated) == response
            mismatch = await client.call_tool("search_evidence", {"query": "rareterm", "mode": "hybrid"})
            assert mismatch.is_error
            assert "different-model" not in _error(mismatch, "embedding_contract")

    asyncio.run(exercise())


def test_search_timeout_returns_a_static_error_without_request_data(tmp_path, monkeypatch):
    import offline_search
    from chroma_hybrid_retrieval import ChromaAccessError
    from rag_mcp import create_server

    def expire(*_args, **_options):
        raise ChromaAccessError("chroma_search_timeout")

    monkeypatch.setattr(offline_search, "open_local_collection", lambda *_: object())
    monkeypatch.setattr(offline_search, "search_evidence", expire)

    async def exercise():
        async with Client(create_server(tmp_path, "evidence"), mode="legacy", read_timeout_seconds=8) as client:
            result = await client.call_tool("search_evidence", {"query": "do-not-echo"})
            assert result.is_error
            assert _error(result, "chroma_search_timeout") == "Evidence retrieval exceeded its time limit."
            assert "do-not-echo" not in result.content[0].text
            assert tmp_path.name not in result.content[0].text

    asyncio.run(exercise())


def test_cancelled_request_retains_busy_slot(tmp_path, monkeypatch):
    import threading
    import offline_search
    from rag_mcp import create_server

    entered = threading.Event()
    release = threading.Event()

    def search(*_args, **_options):
        entered.set()
        assert release.wait(20)
        return []

    monkeypatch.setattr(offline_search, "open_local_collection", lambda *_: object())
    monkeypatch.setattr(offline_search, "search_evidence", search)

    async def exercise():
        async with Client(create_server(tmp_path, "evidence"), mode="legacy", read_timeout_seconds=8) as client:
            first = asyncio.create_task(client.call_tool("search_evidence", {"query": "first"}))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                assert (await client.list_tools()).tools[0].name == "search_evidence"
                second = await client.call_tool("search_evidence", {"query": "overlap"})
                assert second.is_error
                _error(second, "busy")
            finally:
                release.set()
            async with asyncio.timeout(5):
                while True:
                    result = await client.call_tool("search_evidence", {"query": "next"})
                    if not result.is_error:
                        break
                    _error(result, "busy")
                    await asyncio.sleep(0.01)
            assert _payload(result)["hits"] == []

    asyncio.run(exercise())


def test_utf8_bounds_include_the_text_fallback(tmp_path, monkeypatch):
    import offline_search
    import rag_mcp

    monkeypatch.setattr(offline_search, "open_local_collection", lambda *_: object())
    document = '\U0001f984\x01\n"' * 500

    def search(*_args, **_options):
        return [
            {"collection_id": "collection", "chunk_id": str(i), "document": document,
             "meta": {"file_name": "\u6f22" * 250}}
            for i in range(10)
        ]

    monkeypatch.setattr(offline_search, "search_evidence", search)

    async def exercise():
        async with Client(rag_mcp.create_server(tmp_path, "evidence")) as client:
            args = {"query": "needle", "limit": 10}
            result = await client.call_tool("search_evidence", args)
            assert not result.is_error
            hits = _payload(result)["hits"]
            assert len(hits) == 10
            assert all(hit["excerpt"] == document and len(hit["source"]) == 240 for hit in hits)
            rendered = result.content[0].text
            structured_size = len(rendered.encode("utf-8"))
            fallback_size = len(json.dumps(rendered, ensure_ascii=False).encode("utf-8"))
            assert structured_size + fallback_size <= 512 * 1024
            monkeypatch.setattr(rag_mcp, "_MAX_RESULT_BYTES", structured_size + fallback_size - 1)
            error = await client.call_tool("search_evidence", args)
            assert error.is_error
            _error(error, "retrieval_failed")

    asyncio.run(exercise())


def _seed(*stores):
    """Create and close tiny native stores in a child process, never in pytest."""
    program = r'''
import sys
import chromadb
from chromadb.config import Settings

for path, document in zip(sys.argv[1::2], sys.argv[2::2]):
    collection = chromadb.PersistentClient(
        path=path, settings=Settings(anonymized_telemetry=False),
    ).create_collection("evidence", embedding_function=None, metadata={"embedding_model": "fixture"})
    collection.add(
        ids=["same-raw-id"], documents=[document], embeddings=[[1.0, 0.0]],
        metadatas=[{"file_name": "synthetic.txt"}],
    )
'''
    arguments = [sys.executable, "-c", program]
    for path, document in stores:
        arguments.extend([str(path), document])
    subprocess.run(arguments, cwd=ROOT, check=True, capture_output=True, text=True, timeout=120)


def _make_alias(alias, target):
    if os.name == "nt":
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(alias), str(target)], check=True)
    else:
        alias.symlink_to(target, target_is_directory=True)


def _remove_alias(alias):
    if os.name == "nt":
        alias.rmdir()
    else:
        alias.unlink()


def _replace_collection(store, document):
    """Replace one same-name collection without keeping a writer in pytest."""
    program = r'''
import sys
import chromadb
from chromadb.config import Settings

store, document = sys.argv[1:]
client = chromadb.PersistentClient(path=store, settings=Settings(anonymized_telemetry=False))
client.delete_collection("evidence")
collection = client.create_collection(
    "evidence", embedding_function=None, metadata={"embedding_model": "fixture"},
)
collection.add(
    ids=["same-raw-id"], documents=[document], embeddings=[[1.0, 0.0]],
    metadatas=[{"file_name": "replacement.txt"}],
)
'''
    subprocess.run(
        [sys.executable, "-c", program, str(store), document],
        cwd=ROOT, check=True, capture_output=True, text=True, timeout=120,
    )


def _assert_success(result, document):
    assert result.is_error is False
    payload = _payload(result)
    assert payload["schema_version"] == 1 and payload["mode"] == "lexical"
    assert [hit["excerpt"] for hit in payload["hits"]] == [document]
    return payload


def _checked_error(result, code):
    assert result.is_error
    _error(result, code)


def test_same_server_honors_recovery_fence_then_reads_after_clear(tmp_path):
    """Every call is fenced, even after a prior success bound the collection."""
    from chroma_ingest_state import clear, save

    store, state = tmp_path / "store", tmp_path / "state"
    _seed((store, "fence-token original evidence"))

    async def exercise():
        async with _server(store, state) as client:
            _assert_success(
                await client.call_tool("search_evidence", {"query": "fence-token"}),
                "fence-token original evidence",
            )
            save(store, state, {"target": "synthetic"})
            _checked_error(
                await client.call_tool("search_evidence", {"query": "fence-token"}), "recovery_pending",
            )
            _checked_error(await client.call_tool("search_evidence", {"query": "..."}), "recovery_pending")
            clear(store, state)
            _assert_success(
                await client.call_tool("search_evidence", {"query": "fence-token"}),
                "fence-token original evidence",
            )

    asyncio.run(exercise())


def test_server_retains_original_alias_identity_after_retarget(tmp_path):
    """A bound process fails closed after alias retarget; reconnecting selects replacement."""
    original, replacement, alias, state = (
        tmp_path / "original", tmp_path / "replacement", tmp_path / "selected", tmp_path / "state",
    )
    _seed(
        (original, "original-token original evidence"),
        (replacement, "replacement-token replacement evidence"),
    )
    _make_alias(alias, original)

    async def exercise():
        async with _server(alias, state) as client:
            first = _assert_success(
                await client.call_tool("search_evidence", {"query": "original-token"}),
                "original-token original evidence",
            )
            _remove_alias(alias)
            _make_alias(alias, replacement)
            _checked_error(
                await client.call_tool("search_evidence", {"query": "replacement-token"}), "changed",
            )
            _checked_error(
                await client.call_tool("search_evidence", {"query": "replacement-token"}), "changed",
            )

        async with _server(alias, state) as replacement_client:
            second = _assert_success(
                await replacement_client.call_tool("search_evidence", {"query": "replacement-token"}),
                "replacement-token replacement evidence",
            )
            assert first["hits"][0]["evidence_id"] != second["hits"][0]["evidence_id"]

    try:
        asyncio.run(exercise())
    finally:
        if alias.exists() or alias.is_symlink():
            _remove_alias(alias)


def test_server_fences_same_path_collection_replacement(tmp_path):
    """SQLite path reuse cannot bypass a bound collection UUID or opaque namespace."""
    store, state = tmp_path / "store", tmp_path / "state"
    _seed((store, "before-replacement-token original evidence"))

    async def exercise():
        async with _server(store, state) as client:
            first = _assert_success(
                await client.call_tool("search_evidence", {"query": "before-replacement-token"}),
                "before-replacement-token original evidence",
            )
            _replace_collection(store, "after-replacement-token replacement evidence")
            _checked_error(
                await client.call_tool("search_evidence", {"query": "after-replacement-token"}), "changed",
            )
            _checked_error(
                await client.call_tool("search_evidence", {"query": "after-replacement-token"}), "changed",
            )

        async with _server(store, state) as replacement_client:
            second = _assert_success(
                await replacement_client.call_tool("search_evidence", {"query": "after-replacement-token"}),
                "after-replacement-token replacement evidence",
            )
            assert first["hits"][0]["evidence_id"] != second["hits"][0]["evidence_id"]

    asyncio.run(exercise())
