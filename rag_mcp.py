"""A small stdio MCP adapter for bounded local Chroma evidence retrieval."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import unicodedata
from typing import Any

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError


_TOOL_NAME = "search_evidence"
_SCHEMA_VERSION = 1
_MAX_QUERY = 2_000
_MAX_EXCERPT = 2_000
_MAX_SOURCE = 240
_MAX_RESULT_BYTES = 512 * 1024
_EMBEDDING_DIGEST = re.compile(r"(?:sha256:)?[0-9a-fA-F]{64}")
_INPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": _MAX_QUERY},
        "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
        "mode": {"type": "string", "enum": ["lexical", "hybrid"], "default": "lexical"},
    },
    "required": ["query"],
}


def _compact(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _result(payload: dict[str, Any], *, is_error: bool = False) -> types.CallToolResult:
    rendered = _compact(payload)
    fallback = json.dumps(rendered, ensure_ascii=False, separators=(",", ":"))
    if not is_error and len(rendered.encode("utf-8")) + len(fallback.encode("utf-8")) > _MAX_RESULT_BYTES:
        return _error("retrieval_failed")
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=rendered)],
        structured_content=payload,
        is_error=is_error,
    )


def _error(code: str) -> types.CallToolResult:
    messages = {
        "invalid_arguments": "The evidence request arguments are invalid.",
        "busy": "An evidence retrieval is already in progress.",
        "chroma_search_timeout": "Evidence retrieval exceeded its time limit.",
        "hybrid_unavailable": "Hybrid retrieval is not configured for this server.",
        "embedding_contract": "The collection and configured embedding model are incompatible.",
        "embedding_unavailable": "The local embedding provider is unavailable.",
        "retrieval_failed": "Evidence retrieval could not be completed.",
        "missing_store": "The selected Chroma store is unavailable.",
        "missing_collection": "The selected Chroma collection is unavailable.",
        "empty_collection": "The selected Chroma collection is empty.",
        "corrupt": "The selected Chroma store is unavailable.",
        "incompatible": "The selected Chroma store is unavailable.",
        "unavailable_store": "The selected Chroma store is unavailable.",
        "permission": "The selected Chroma store is unavailable.",
        "recovery_pending": "Complete Chroma ingestion recovery before retrying.",
        "changed": "The selected Chroma store changed during retrieval.",
    }
    return _result(
        {"schema_version": _SCHEMA_VERSION, "error": {"code": code, "message": messages.get(code, messages["retrieval_failed"])}},
        is_error=True,
    )


def _arguments(value: Any) -> tuple[str, int, str] | None:
    if not isinstance(value, dict) or set(value) - {"query", "limit", "mode"}:
        return None
    query = value.get("query")
    limit = value.get("limit", 5)
    mode = value.get("mode", "lexical")
    if (
        not isinstance(query, str) or not query.strip() or len(query) > _MAX_QUERY
        or type(limit) is not int or not 1 <= limit <= 10
        or not isinstance(mode, str) or mode not in {"lexical", "hybrid"}
    ):
        return None
    try:
        query.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return query, limit, mode


def _source(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    name = PureWindowsPath(value).name
    name = "".join(char for char in name if not unicodedata.category(char).startswith("C"))
    if name in {".", ".."} or re.fullmatch(r"[A-Za-z]:", name):
        return ""
    return name[:_MAX_SOURCE]


def _evidence_id(collection_id: Any, chunk_id: Any) -> str:
    raw = json.dumps(
        ["easy-local-rag-evidence-v1", str(collection_id), str(chunk_id)],
        ensure_ascii=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _payload(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    hits = []
    for rank, row in enumerate(rows, 1):
        document = row["document"]
        hits.append({
            "rank": rank,
            "evidence_id": _evidence_id(row["collection_id"], row["chunk_id"]),
            "source": _source((row.get("meta") or {}).get("file_name")),
            "excerpt": document[:_MAX_EXCERPT],
            "truncated": len(document) > _MAX_EXCERPT,
        })
    return {"schema_version": _SCHEMA_VERSION, "mode": mode, "hits": hits}


def create_server(
    store: str | os.PathLike[str], collection: str, *, embedding_model: str | None = None,
    embedding_digest: str | None = None,
) -> Server:
    """Create the MCP server without opening the configured Chroma store."""
    selected = None
    active: asyncio.Future[types.CallToolResult] | None = None
    hybrid_ready = (
        isinstance(embedding_model, str) and bool(embedding_model.strip())
        and isinstance(embedding_digest, str)
        and bool(_EMBEDDING_DIGEST.fullmatch(embedding_digest.strip()))
    )

    tool = types.Tool(
        name=_TOOL_NAME,
        description="Search the launch-selected local collection for evidence excerpts.",
        input_schema=_INPUT_SCHEMA,
        annotations=types.ToolAnnotations(read_only_hint=True, open_world_hint=False),
    )

    async def list_tools(_ctx, _params):
        return types.ListToolsResult(tools=[tool])

    def search(query: str, limit: int, mode: str):
        nonlocal selected
        from offline_search import open_local_collection, search_evidence

        if selected is None:
            selected = open_local_collection(str(store), collection)
        if mode == "lexical":
            return search_evidence(selected, query, limit=limit)

        from chroma_ingest import _OllamaEmbedder

        def embed():
            # The guarded retrieval checks collection/modality compatibility before
            # invoking this callback. The provider is never opened for rejected stores.
            provider = _OllamaEmbedder(embedding_model, expected_digest=embedding_digest)
            try:
                return provider(query)
            finally:
                provider.close()

        return search_evidence(
            selected, query, limit=limit, embedding_model=embedding_model, embed=embed,
        )

    def retrieve(query: str, limit: int, mode: str) -> types.CallToolResult:
        try:
            return _result(_payload(search(query, limit, mode), mode))
        except Exception as error:
            from chroma_hybrid_retrieval import ChromaAccessError
            from embedding_contract import EmbeddingContractError
            from chroma_ingest import IngestError

            if isinstance(error, ChromaAccessError):
                return _error(error.code)
            if isinstance(error, EmbeddingContractError):
                return _error("embedding_contract")
            if isinstance(error, IngestError):
                return _error("embedding_unavailable")
            return _error("retrieval_failed")

    async def call_tool(_ctx, params):
        nonlocal active
        if params.name != _TOOL_NAME:
            raise MCPError(code=types.INVALID_PARAMS, message="Unknown evidence tool.")
        arguments = _arguments(params.arguments)
        if arguments is None:
            return _error("invalid_arguments")
        query, limit, mode = arguments
        if mode == "hybrid" and not hybrid_ready:
            return _error("hybrid_unavailable")
        if active is not None and not active.done():
            return _error("busy")

        future = asyncio.get_running_loop().run_in_executor(None, retrieve, query, limit, mode)
        active = future

        def release(done):
            nonlocal active
            if active is done:
                active = None

        future.add_done_callback(release)
        return await asyncio.shield(future)

    return Server(
        "easy-local-rag-evidence",
        get_tool_input_schema=lambda name: _INPUT_SCHEMA if name == _TOOL_NAME else None,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def _store_argument(value: str) -> str:
    normalized = value.replace("\\", "/")
    if not value or normalized.startswith(("//", "/??/")):
        raise argparse.ArgumentTypeError("--store must be an ordinary absolute local path")
    if not Path(value).is_absolute():
        raise argparse.ArgumentTypeError("--store must be an ordinary absolute local path")
    return value


def _nonblank_argument(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("--collection must not be blank")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=_store_argument)
    parser.add_argument("--collection", required=True, type=_nonblank_argument)
    parser.add_argument("--embedding-model")
    parser.add_argument("--embedding-digest")
    return parser


async def _serve(args: argparse.Namespace) -> None:
    server = create_server(
        args.store, args.collection, embedding_model=args.embedding_model, embedding_digest=args.embedding_digest,
    )
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if (args.embedding_model is None) != (args.embedding_digest is None):
        parser.error("--embedding-model and --embedding-digest must be provided together")
    if args.embedding_model is not None and not args.embedding_model.strip():
        parser.error("--embedding-model must not be blank")
    if args.embedding_digest is not None and not _EMBEDDING_DIGEST.fullmatch(args.embedding_digest.strip()):
        parser.error("--embedding-digest must be a SHA-256 digest")
    asyncio.run(_serve(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
