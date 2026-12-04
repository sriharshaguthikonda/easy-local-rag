"""Measure maintained Chroma lexical retrieval without printing document text.

Synthetic runs exercise public retrieval using generated data. Corpus runs require a marked disposable copy and isolated application state because native Chroma readers can update store bookkeeping.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import threading
import time
from uuid import uuid4


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=25_601, help="synthetic rows to create")
    parser.add_argument("--check", action="store_true", help="assert synthetic correctness and report timings")
    parser.add_argument("--store", type=Path, help="marked disposable Chroma copy")
    parser.add_argument("--collection", help="collection name required with --store")
    parser.add_argument("--query", help="query required with --store")
    parser.add_argument("--runs", type=int, default=20, help="warm queries to time")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--state-dir", type=Path,
        help="independently supplied isolated application-state root for a store benchmark",
    )
    parser.add_argument(
        "--verify-ingestion",
        action="store_true",
        help="verify a post-insertion search on the disposable synthetic store",
    )
    return parser


def _validate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.rows < 2:
        parser.error("--rows must be at least 2")
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.store and (not args.collection or not args.query):
        parser.error("--store requires --collection and --query")
    if not args.store and any((args.collection, args.query)):
        parser.error("--collection and --query require --store")
    if args.state_dir and not args.store:
        parser.error("--state-dir requires --store")
    if args.store and not args.state_dir:
        parser.error("--store requires --state-dir")


def _elapsed(callable_):
    started = perf_counter()
    result = callable_()
    return perf_counter() - started, result


def _summarize(durations: list[float]) -> dict[str, float]:
    ordered = sorted(durations)
    percentile = ordered[round((len(ordered) - 1) * 0.95)]
    return {
        "count": len(durations),
        "mean_seconds": round(sum(durations) / len(durations), 6),
        "p95_seconds": round(percentile, 6),
        "max_seconds": round(max(durations), 6),
    }


@contextmanager
def _isolated_state_directory(state_dir: Path | None):
    if state_dir is None:
        yield
        return
    state_dir = state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    variable = "LOCALAPPDATA" if os.name == "nt" else "XDG_STATE_HOME"
    previous = os.environ.get(variable)
    os.environ[variable] = str(state_dir)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = previous


def _cache_metrics(store: Path, hybrid) -> dict[str, object]:
    directory = hybrid.lexical.store_directory(hybrid.state_root(), store)
    indexes = sorted(directory.glob("*.sqlite"))
    if not indexes:
        return {"index_bytes": None, "sqlite_cache_kib": None}
    with hybrid.lexical.LexicalIndex.open(indexes[0]) as index:
        cache_kib = -index.connection.execute("PRAGMA cache_size").fetchone()[0]
    return {"index_bytes": indexes[0].stat().st_size, "sqlite_cache_kib": cache_kib}


def _try_store_lock(store: Path, hybrid) -> bool:
    """Return whether the maintained store lock is immediately available."""
    directory = hybrid.state_root() / "easy-local-rag" / "chroma-locks"
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(hybrid.canonical_store_path(store).encode("utf-8")).hexdigest()
    with (directory / f"{digest}.lock").open("a+b", buffering=0) as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True


class _LockProbe:
    """Sample the advisory store lock and report the longest observed hold."""

    def __init__(self, store: Path, hybrid):
        self.store = store
        self.hybrid = hybrid
        self.longest_seconds = 0.0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        held_since = None
        while not self._stop.is_set():
            if _try_store_lock(self.store, self.hybrid):
                held_since = None
            else:
                self.samples += 1
                held_since = held_since or time.monotonic()
                self.longest_seconds = max(self.longest_seconds, time.monotonic() - held_since)
            time.sleep(0.02)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()


def _synthetic_collection(directory: str, rows: int):
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=directory, settings=Settings(anonymized_telemetry=False))
    from embedding_contract import DEFAULT_EMBEDDING_MODEL
    collection = client.create_collection(
        "retrieval_benchmark", embedding_function=None, metadata={"embedding_model": DEFAULT_EMBEDDING_MODEL}
    )
    target = f"benchmark-{rows - 1:07d}"
    for start in range(0, rows, 512):
        ids = [f"benchmark-{number:07d}" for number in range(start, min(rows, start + 512))]
        documents = [
            "benchmark corpus passage rare-benchmark-token" if item == target else "benchmark corpus passage"
            for item in ids
        ]
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=[[1.0, 0.0]] * len(ids),
            metadatas=[{"file_name": f"{item}.txt"} for item in ids],
        )
    return client, collection, target


def _measure_index(selection, top_k, *, build):
    program = """
import json, sys, time, tracemalloc
import chroma_hybrid_retrieval as hybrid
selection, top_k, build = json.load(sys.stdin)
if build:
    start = time.perf_counter()
    stamp = hybrid._ensure_lexical(selection)
    if stamp is None:
        raise RuntimeError("synthetic index was not built")
    print(json.dumps({"build_seconds": time.perf_counter() - start}))
else:
    tracemalloc.start()
    hybrid._capture_selection(selection, None, {
        "query": "rare-benchmark-token", "vector_weight": 0, "lexical_weight": 1, "top_k": top_k,
    })
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    directory, _ = hybrid._lexical_scope(selection)
    (path,) = directory.glob("*.sqlite")
    with hybrid.lexical.LexicalIndex.open(path) as index:
        cache = -index.connection.execute("PRAGMA cache_size").fetchone()[0]
    print(json.dumps({"python_peak_bytes": peak, "sqlite_cache_kib": cache, "index_bytes": path.stat().st_size}))
"""
    child = subprocess.run(
        [sys.executable, "-c", program], cwd=REPOSITORY_ROOT,
        input=json.dumps([selection, top_k, build]), capture_output=True, encoding="utf-8",
        check=True, timeout=900,
    )
    return json.loads(child.stdout)


def _synthetic(args: argparse.Namespace) -> dict[str, object]:
    import chroma_hybrid_retrieval as hybrid
    from chroma_hybrid_retrieval import persistent_selection, search_collection
    from embedding_contract import DEFAULT_EMBEDDING_MODEL

    with TemporaryDirectory(prefix="easy-rag-benchmark-", ignore_cleanup_errors=True) as directory, \
            _isolated_state_directory(Path(directory) / "state"):
        client, collection, target = _synthetic_collection(str(Path(directory) / "store"), args.rows)
        selection = persistent_selection(collection)

        def lexical_search():
            return search_collection(
                collection, "rare-benchmark-token", vector_weight=0, lexical_weight=1, top_k=args.top_k
            )
        def hybrid_search():
            return search_collection(
                collection, "rare-benchmark-token", embedding_model=DEFAULT_EMBEDDING_MODEL,
                embed=lambda: [1.0, 0.0], vector_weight=0.2, lexical_weight=0.8, top_k=args.top_k
            )

        store_path = Path(directory) / "store"
        with _LockProbe(store_path, hybrid) as cold_lock:
            cold_seconds, cold_hits = _elapsed(hybrid_search)
        with _LockProbe(store_path, hybrid) as warm_lock:
            hybrid_warm = [_elapsed(hybrid_search)[0] for _ in range(args.runs)]
            lexical_warm = [_elapsed(lexical_search)[0] for _ in range(args.runs)]
        try:
            post_mutation_seconds = None
            post_mutation_hits = []
            post_mutation_lock = None
            if args.verify_ingestion:
                collection.upsert(
                    ids=["benchmark-mutation"], documents=["rare-benchmark-token after mutation"],
                    embeddings=[[1.0, 0.0]], metadatas=[{"file_name": "mutation.txt"}],
                )
                with _LockProbe(store_path, hybrid) as post_mutation_lock:
                    post_mutation_seconds, post_mutation_hits = _elapsed(hybrid_search)
            metrics = _measure_index(selection, args.top_k, build=False)
            with _isolated_state_directory(Path(directory) / "build-state"):
                build = _measure_index(selection, args.top_k, build=True)
            metrics["build_rows_per_second"] = args.rows / build["build_seconds"]
        finally:
            client._system.stop()

    if args.check:
        if not any(hit["chunk_id"] == target for hit in cold_hits):
            raise RuntimeError("synthetic cold hybrid search did not return the unique target")
        if args.verify_ingestion and not any(hit["chunk_id"] == "benchmark-mutation" for hit in post_mutation_hits):
            raise RuntimeError("synthetic post-mutation search did not observe the inserted row")
        if (metrics["build_rows_per_second"] < 8_000 or metrics["python_peak_bytes"] > 24 * 1024**2
                or metrics["sqlite_cache_kib"] > 4096 or metrics["index_bytes"] > 2 * 1024**3):
            raise RuntimeError(f"synthetic P6 resource or throughput limit exceeded: {metrics}")

    return {
        **metrics,
        "mode": "synthetic",
        "rows": args.rows,
        "cold_seconds": round(cold_seconds, 6),
        "warm_hybrid": _summarize(hybrid_warm),
        "warm_lexical": _summarize(lexical_warm),
        "post_ingestion_seconds": round(post_mutation_seconds, 6) if post_mutation_seconds is not None else None,
        "lock_holds_seconds": {
            "cold": round(cold_lock.longest_seconds, 6) if cold_lock.samples else None,
            "warm": round(warm_lock.longest_seconds, 6) if warm_lock.samples else None,
            "post_ingestion": round(post_mutation_lock.longest_seconds, 6)
            if post_mutation_lock and post_mutation_lock.samples else None,
        },
    }


def _real_store(args: argparse.Namespace) -> dict[str, object]:
    from chroma_hybrid_retrieval import search_store
    from embedding_contract import DEFAULT_EMBEDDING_MODEL
    import chromadb
    from chromadb.config import Settings

    if not args.store.is_dir():
        raise RuntimeError("--store must name an existing Chroma directory")

    source = args.store.resolve()
    marker = source / ".easy-local-rag-benchmark-disposable"
    if not marker.is_file() or marker.is_symlink():
        raise RuntimeError("--store requires a marked disposable Chroma copy")
    if args.state_dir is None:
        raise RuntimeError("--store requires an independent --state-dir")
    state = args.state_dir.resolve()
    if state.is_relative_to(source) or source.is_relative_to(state):
        raise RuntimeError("--state-dir and the disposable copy must not overlap")

    client = chromadb.PersistentClient(path=str(source), settings=Settings(anonymized_telemetry=False))
    try:
        collection = client.get_collection(args.collection, embedding_function=None)
        stored = collection.get(limit=1, include=["embeddings"])["embeddings"]
    finally:
        client._system.stop()
    if stored is None or len(stored) == 0 or stored[0] is None or len(stored[0]) == 0:
        raise RuntimeError("the benchmark collection has no stored vector for the hybrid timing")
    embedding = [float(value) for value in stored[0]]

    def lexical_search(store=source, query=args.query):
        return search_store(str(store), args.collection, query, top_k=args.top_k, vector_weight=0, lexical_weight=1)

    def hybrid_search(store=source, query=args.query):
        return search_store(
            str(store), args.collection, query, embedding_model=DEFAULT_EMBEDDING_MODEL, embed=lambda: embedding,
            top_k=args.top_k, vector_weight=0.5, lexical_weight=0.5,
        )

    with _isolated_state_directory(args.state_dir):
        import chroma_hybrid_retrieval as hybrid
        with _LockProbe(source, hybrid) as probe:
            first_query_seconds, _ = _elapsed(hybrid_search)
            hybrid_warm = [_elapsed(hybrid_search)[0] for _ in range(args.runs)]
            lexical_warm = [_elapsed(lexical_search)[0] for _ in range(args.runs)]
        metrics = _cache_metrics(source, hybrid)
        ingestion_seconds = None
        if args.verify_ingestion:
            marker = source / ".easy-local-rag-benchmark-disposable"
            if not marker.is_file():
                raise RuntimeError("--verify-ingestion requires the target store's disposable marker file")
            ingestion_seconds = _verify_disposable_ingestion(source, args.collection, hybrid_search, args.top_k)

    return {
        "mode": "disposable_store_timing",
        "rows": None,
        "cold_seconds": round(first_query_seconds, 6),
        "warm_hybrid": _summarize(hybrid_warm),
        "warm_lexical": _summarize(lexical_warm),
        "post_ingestion_seconds": round(ingestion_seconds, 6) if ingestion_seconds is not None else None,
        "longest_lock_hold_seconds": round(probe.longest_seconds, 6),
        "lock_probe_samples": probe.samples,
        "p5_lock_hold_verified": probe.samples > 0,
        "derived_cache": metrics,
        "note": "Document text and result identifiers are intentionally omitted.",
    }


def _verify_disposable_ingestion(copy: Path, collection_name: str, search, top_k: int) -> float:
    """Add one synthetic row only to a caller-marked disposable Chroma copy."""
    import chromadb
    from chromadb.api.client import Client
    from chromadb.config import Settings

    Client.clear_system_cache()
    client = chromadb.PersistentClient(path=str(copy), settings=Settings(anonymized_telemetry=False))
    try:
        collection = client.get_collection(collection_name, embedding_function=None)
        sample = collection.get(limit=1, include=["embeddings"])
        vectors = sample.get("embeddings")
        if vectors is None or len(vectors) == 0 or vectors[0] is None or len(vectors[0]) == 0:
            raise RuntimeError("the disposable collection has no stored embedding to reuse")
        token = f"benchmarkingest{uuid4().hex}"
        row_id = f"benchmark-row-{uuid4().hex}"
        collection.add(
            ids=[row_id], documents=[token], embeddings=[[float(value) for value in vectors[0]]],
            metadatas=[{"file_name": "benchmark-ingestion.txt"}],
        )
        # The caller's production hybrid search uses the existing collection
        # vector. The unique token confirms the lexical sync after the write.
        elapsed, hits = _elapsed(lambda: search(query=token))
    finally:
        client._system.stop()
    if not any(hit.get("chunk_id") == row_id for hit in hits):
        raise RuntimeError("the disposable post-ingestion search did not return its synthetic row")
    return elapsed


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    _validate(args, parser)
    result = _real_store(args) if args.store else _synthetic(args)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
