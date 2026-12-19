"""Offline, privacy-preserving retrieval evaluation for maintained Chroma.

The controller never opens a native Chroma handle. The native builder reads
temporary local rows. Reports identify ranked chunks by ordinal.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import statistics
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable, Mapping, Sequence
from uuid import uuid4

from retrieval_eval_data import (
    Dataset, EvaluationError, describe, load_dataset, score_ranking,
)


_PROFILES = {
    "lexical": (0.0, 1.0),
    "vector": (1.0, 0.0),
    "hybrid": (1.0, 1.0),
    "hybrid-vector-heavy": (0.5, 0.2),
}
_CUT_OFF = 10


def _safe_group(value: object) -> str:
    """Keep the standard categories. Report arbitrary labels as hashes."""
    value = str(value).casefold()
    if value in {"exact", "rare", "paraphrase", "variant", "context", "duplicate", "answerless", "answered", "beir"}:
        return value
    return "group-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _vector(value: object, *, expected_dimension: int | None = None) -> list[float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise EvaluationError("invalid_embedding")
    try:
        result = [float(item) for item in value]
    except (TypeError, ValueError) as error:
        raise EvaluationError("invalid_embedding") from error
    if expected_dimension is not None and len(result) != expected_dimension:
        raise EvaluationError("embedding_dimension_mismatch")
    if not all(math.isfinite(item) and abs(item) <= 3.4028234663852886e38 for item in result):
        raise EvaluationError("invalid_embedding")
    if not any(item != 0.0 for item in result):
        raise EvaluationError("zero_embedding")
    return result


def _vectors(dataset, embed: Callable[[str], Sequence[float]]):
    rows: list[tuple[str, list[float]]] = []
    dimension = None
    document_vectors = {}
    query_vectors = {}
    for document in dataset.documents:
        vector = _vector(embed(document.text), expected_dimension=dimension)
        dimension = len(vector)
        document_vectors[document.id] = vector
        rows.append(("d:" + document.id, vector))
    for query in dataset.queries:
        vector = _vector(embed(query.text), expected_dimension=dimension)
        dimension = len(vector)
        query_vectors[query.id] = vector
        rows.append(("q:" + query.id, vector))
    digest = hashlib.sha256()
    for key, vector in sorted(rows):
        encoded = key.encode("utf-8")
        digest.update(struct.pack("<I", len(encoded)))
        digest.update(encoded)
        digest.update(struct.pack("<I", len(vector)))
        digest.update(struct.pack("<%sf" % len(vector), *vector))
    return document_vectors, query_vectors, dimension, digest.hexdigest()


@contextmanager
def _isolated_state(directory: Path):
    previous = {key: os.environ.get(key) for key in ("LOCALAPPDATA", "XDG_STATE_HOME")}
    directory.mkdir(parents=True, exist_ok=True)
    # The retrieval module honors either variable on every platform.
    os.environ["LOCALAPPDATA"] = str(directory)
    os.environ["XDG_STATE_HOME"] = str(directory)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _native_payload(dataset, vectors, model: str, collection: str):
    documents = []
    expected = {}
    for ordinal, document in enumerate(dataset.documents, 1):
        native_id = f"e{ordinal:08d}"
        # ``file_name`` is part of the maintained lexical/retrieval contract.
        expected[native_id] = (document.text, document.path, document.source, ordinal, document.id)
        documents.append({
            "id": native_id, "document": document.text, "embedding": vectors[document.id],
            "metadata": {"file_name": document.path, "evaluation_ordinal": ordinal},
        })
    return {"path": None, "collection": collection, "model": model, "documents": documents}, expected


def _build_native(payload: Mapping[str, object], directory: Path) -> None:
    # JSONL keeps native bootstrap bounded for real corpora; the only stdin
    # value is a private TempDirectory path, never corpus material or args.
    request = dict(payload)
    request["path"] = str(directory)
    payload_file = directory.parent / "native-input.jsonl"
    with payload_file.open("w", encoding="utf-8") as handle:
        header = {key: value for key, value in request.items() if key != "documents"}
        handle.write(json.dumps(header, separators=(",", ":")) + "\n")
        for row in request["documents"]:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "_build"], input=str(payload_file),
        text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        check=False, timeout=900,
    )
    payload_file.unlink()
    if completed.returncode or completed.stdout.strip() != "ok":
        raise EvaluationError("evaluation_store_unavailable")


def _build_child() -> int:
    try:
        payload_file = Path(sys.stdin.read().strip())
        with payload_file.open(encoding="utf-8") as handle:
            payload = json.loads(next(handle))
        from chromadb import PersistentClient
        from chromadb.config import Settings
        directory = payload["path"]
        collection = PersistentClient(path=directory, settings=Settings(anonymized_telemetry=False)).create_collection(
            payload["collection"], embedding_function=None,
            metadata={"embedding_model": payload["model"]},
        )
        rows = []
        with payload_file.open(encoding="utf-8") as handle:
            next(handle)
            for line in handle:
                rows.append(json.loads(line))
                if len(rows) < 128:
                    continue
                batch, rows = rows, []
                collection.add(ids=[row["id"] for row in batch], documents=[row["document"] for row in batch], embeddings=[row["embedding"] for row in batch], metadatas=[row["metadata"] for row in batch])
        if rows:
            batch = rows
            collection.add(
                ids=[row["id"] for row in batch], documents=[row["document"] for row in batch],
                embeddings=[row["embedding"] for row in batch], metadatas=[row["metadata"] for row in batch],
            )
    except Exception:
        return 2
    sys.stdout.write("ok")
    return 0


def _checked_ranking(rows, expected):
    ranking, sources, chunks = [], [], []
    seen = set()
    for row in rows:
        native_id = row.get("chunk_id")
        if native_id in seen:
            raise EvaluationError("duplicate_retrieval_result")
        seen.add(native_id)
        snapshot = expected.get(native_id)
        if snapshot is None:
            raise EvaluationError("unknown_retrieval_result")
        text, path, source, ordinal, document_id = snapshot
        meta = row.get("meta")
        if row.get("document") != text or not isinstance(meta, Mapping) or meta.get("file_name") != path:
            raise EvaluationError("retrieval_snapshot_mismatch")
        ranking.append(ordinal)
        sources.append(source)
        chunks.append(document_id)
    return ranking, sources, chunks


def _summary(rows, *, comparison=None):
    metrics = [row["metrics"] for row in rows]
    exact = [row for row in rows if row["category"] == "exact"]
    answerless = [row for row in rows if row["category"] == "answerless"]
    context = [row["required"] for row in rows if row["required"] is not None]
    returned = sum(len(row["ranking"]) for row in rows)
    summary = {
        "queries": len(rows), "no_hit": sum(not row["ranking"] for row in rows),
        "answerless": len(answerless),
        "answerless_with_hits": sum(bool(row["ranking"]) for row in answerless),
        "answerless_returned": sum(len(row["ranking"]) for row in answerless),
        "exact_queries": len(exact),
        "exact_top1": sum(row["top_grade"] == 2 for row in exact),
        "required_context_queries": len(context),
        "required_context_complete": sum(item["complete"] for item in context),
        "source_resolution": {"checked": returned, "matched": returned},
        "mean_repeated_source_rate": statistics.mean(row["repeated_source_rate"] for row in rows),
    }
    for key in ("ndcg", "rr", "precision", "recall", "judged"):
        observed = [metric[key] for metric in metrics if metric[key] is not None]
        summary["mean_ndcg" if key == "ndcg" else "macro_" + key] = statistics.mean(observed) if observed else None
    slices = {}
    for category in sorted({row["category"] for row in rows}):
        group = [row["metrics"] for row in rows if row["category"] == category]
        ndcg = [value["ndcg"] for value in group if value["ndcg"] is not None]
        slices[category] = {"queries": len(group), "mean_ndcg": sum(ndcg) / len(ndcg) if ndcg else None}
    summary["slices"] = slices
    if comparison is not None:
        paired = [a["metrics"]["ndcg"] - b["metrics"]["ndcg"] for a, b in zip(rows, comparison, strict=True)
                  if a["metrics"]["ndcg"] is not None and b["metrics"]["ndcg"] is not None]
        summary["paired_ndcg_vs_hybrid"] = sum(paired) / len(paired) if paired else None
        summary["paired_wins_ties_losses_vs_hybrid"] = {
            "wins": sum(value > 0 for value in paired), "ties": sum(value == 0 for value in paired),
            "losses": sum(value < 0 for value in paired),
        }
    return summary


def _cache_diagnostic(store: Path) -> dict[str, object]:
    """Only expose cache presence/size, never its location or indexed text."""
    try:
        import chroma_lexical_index as lexical
        from chroma_hybrid_retrieval import state_root
        indexes = list(lexical.store_directory(state_root(), store).glob("*.sqlite"))
        return {"persistent_fts_materialized": bool(indexes),
                "persistent_fts_bytes": sum(item.stat().st_size for item in indexes)}
    except (OSError, ImportError):
        return {"persistent_fts_materialized": False, "persistent_fts_bytes": None}


def evaluate(
    dataset: Dataset, *, model: str, model_digest: str, embed: Callable[[str], Sequence[float]],
    fusion: str = "relative",
):
    """Evaluate validated input from a standalone benchmark process."""
    if not isinstance(model, str) or not model.strip() or not isinstance(model_digest, str) or not model_digest.strip():
        raise EvaluationError("invalid_model_provenance")
    docs, queries, dimension, vector_digest = _vectors(dataset, embed)
    collection_name = "evaluation_" + uuid4().hex
    payload, expected = _native_payload(dataset, docs, model, collection_name)
    profiles = {name: {"queries": []} for name in _PROFILES}
    timings = {name: [] for name in _PROFILES}
    cache = {"persistent_fts_materialized": False, "persistent_fts_bytes": None}
    with TemporaryDirectory(prefix="easy-rag-evaluation-") as temp:
        root = Path(temp)
        store, state = root / "store", root / "state"
        with _isolated_state(state):
            _build_native(payload, store)
            from chroma_hybrid_retrieval import open_existing_collection, search_store
            selection = open_existing_collection(store, collection_name)
            def retrieve(query, name):
                vector_weight, lexical_weight = _PROFILES[name]
                return search_store(
                    selection.path, selection.name, query.text, embedding_model=model,
                    embed=lambda: queries[query.id], expected_id=selection.id,
                    expected_file_identity=selection.file_identity, top_k=_CUT_OFF,
                    additional=0, vector_weight=vector_weight, lexical_weight=lexical_weight,
                    keyword_weight=0, phrase_weight=0, fusion=fusion,
                )

            # Cold lexical timing includes first use and any derived index build.
            warm = next((query for query in dataset.queries if any(char.isalnum() for char in query.text)),
                        dataset.queries[0])
            cache_started = perf_counter()
            _checked_ranking(retrieve(warm, "lexical"), expected)
            cold_seconds = perf_counter() - cache_started
            cache = _cache_diagnostic(store)
            cache["first_lexical_seconds"] = cold_seconds
            for name in _PROFILES:
                if name != "lexical":
                    _checked_ranking(retrieve(warm, name), expected)
            names = list(_PROFILES)
            for query_index, query in enumerate(dataset.queries):
                rotated = names[query_index % len(names):] + names[:query_index % len(names)]
                for name in rotated:
                    started = perf_counter()
                    rows = retrieve(query, name)
                    timings[name].append(perf_counter() - started)
                    ranking, source_ranking, chunks = _checked_ranking(rows, expected)
                    judged_ranking = source_ranking if dataset.input_format == "beir" else chunks
                    grades = dict(query.grades)
                    if dataset.input_format == "bundle":
                        for identifier in judged_ranking:
                            grades.setdefault(identifier, 0)
                    metrics = score_ranking(grades, judged_ranking, cutoff=_CUT_OFF)
                    required = tuple(query.required)
                    found = set(judged_ranking)
                    profiles[name]["queries"].append({
                        "category": _safe_group(query.group), "ranking": ranking, "metrics": metrics,
                        "top_grade": grades.get(judged_ranking[0]) if judged_ranking else None,
                        "required": {"coverage": sum(item in found for item in required) / len(required),
                                     "complete": all(item in found for item in required)} if required else None,
                        "repeated_source_rate": (1 - len(set(source_ranking)) / len(source_ranking)) if source_ranking else 0.0,
                    })
    hybrid = profiles["hybrid"]["queries"]
    for name, profile in profiles.items():
        profile["summary"] = _summary(profile["queries"], comparison=None if name == "hybrid" else hybrid)
        ordered = sorted(timings[name])
        profile["retrieval_latency_seconds"] = {
            "count": len(ordered), "p50": statistics.median(ordered),
            "p95": ordered[math.ceil(len(ordered) * .95) - 1],
        }
    source_counts = {}
    for document in dataset.documents:
        source_counts[document.source] = source_counts.get(document.source, 0) + 1
    repeated = sum(count for count in source_counts.values() if count > 1)
    return {
        "profiles": profiles,
        "diagnostics": {
            "documents": len(dataset.documents), "source_count": len(source_counts),
            "repeated_source_rate": repeated / len(dataset.documents) if dataset.documents else 0.0,
            **cache,
        },
        "manifest": {
            "schema": 1, "python": platform.python_version(), "platform": platform.platform(),
            "chroma": version("chromadb"), "ir_measures": version("ir_measures"),
            "sqlite": sqlite3.sqlite_version,
            "model": model, "model_digest": model_digest, "vector_digest": vector_digest,
            "input_sha256": describe(dataset)["input_sha256"], "input_format": dataset.input_format,
            "parameters": {"top_k": _CUT_OFF, "additional": 0, "window": 50, "boosts": False, "fusion": fusion,
                           "profiles": {name: {"vector_weight": weights[0], "lexical_weight": weights[1]} for name, weights in _PROFILES.items()}},
            "query_schedule": "rotate-profiles-by-query-ordinal", "dimension": dimension,
        },
    }


def _cli(argv=None):
    parser = argparse.ArgumentParser(prog="retrieval-evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("describe", "run"):
        command = sub.add_parser(name)
        command.add_argument("input", type=Path)
        command.add_argument("--format", choices=("bundle", "beir"), default="bundle")
        command.add_argument("--query-limit", type=int)
        if name == "run":
            command.add_argument("--model", required=True)
            command.add_argument("--model-digest", required=True)
            command.add_argument("--input-sha256", required=True)
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--fusion", choices=("relative", "rrf"), default="relative")
    args = parser.parse_args(argv)
    try:
        if args.query_limit is not None and args.query_limit < 1:
            raise EvaluationError("invalid_query_limit")
        dataset = load_dataset(args.input, input_format=args.format, query_limit=args.query_limit)
        if args.command == "describe":
            print(json.dumps(describe(dataset), sort_keys=True))
            return 0
        if args.output.exists() or args.output.is_symlink():
            raise EvaluationError("output_exists")
        if describe(dataset)["input_sha256"] != args.input_sha256:
            raise EvaluationError("input_digest_mismatch")
        from chroma_hybrid_retrieval import RetrievalError
        from chroma_ingest import _OllamaEmbedder
        from ingest_documents import IngestError
        try:
            provider = _OllamaEmbedder(args.model, expected_digest=args.model_digest)
            try:
                report = evaluate(dataset, model=args.model, model_digest=provider.digest, embed=provider,
                                  fusion=args.fusion)
            finally:
                provider.close()
            verifier = _OllamaEmbedder(args.model, expected_digest=args.model_digest)
            verifier.close()
        except IngestError:
            parser.exit(2, "retrieval-evaluation: local embedding provider rejected the run\n")
        except (RetrievalError, subprocess.SubprocessError):
            parser.exit(2, "retrieval-evaluation: maintained retrieval failed\n")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        descriptor = os.open(args.output, flags, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(report, handle, sort_keys=True, separators=(",", ":"))
        return 0
    except (EvaluationError, ValueError, OSError):
        parser.exit(2, "retrieval-evaluation: invalid evaluation input\n")


if __name__ == "__main__":
    raise SystemExit(_build_child() if len(sys.argv) == 2 and sys.argv[1] == "_build" else _cli())
