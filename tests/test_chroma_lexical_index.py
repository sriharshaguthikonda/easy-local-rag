"""Issue #90: the maintained Chroma lexical index persists across searches."""

import hashlib
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest

import chroma_hybrid_retrieval as hybrid
import chroma_lexical_index as lexical


CASES = Path(__file__).with_name("chroma_lexical_index_cases.py")


def test_native_persistent_lexical_index_cases():
    # Keep Chroma's Rust writer outside the process that imports Qt and SDK fakes.
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(CASES), "-q", "-s", "--tb=short", "-p", "no:cacheprovider"],
        cwd=CASES.parents[1], capture_output=True, encoding="utf-8", errors="replace", timeout=1500,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout.strip())


def test_capture_without_an_index_stays_the_request_scoped_reference():
    target = SimpleNamespace(
        id="synthetic",
        get=lambda **_: {"ids": ["b", "a"], "documents": ["needle twice", "needle"], "metadatas": [{}, {}]},
    )
    rows = hybrid.capture(target, "needle", top_k=2)
    assert [(row["chunk_id"], row["bm25_score"] > 0) for row in rows] == [("a", True), ("b", True)]


def test_a_marker_applies_to_one_layout_only(tmp_path):
    lexical.reject(tmp_path, "no-direct-read", "layout-a")
    assert lexical.marker(tmp_path, "no-direct-read", "layout-a")
    assert not lexical.marker(tmp_path, "no-direct-read", "layout-b")
    assert not (tmp_path / "no-direct-read").exists()
    assert not lexical.marker(tmp_path, "absent", "layout-a")


def test_the_index_directory_is_keyed_by_the_canonical_store_path(tmp_path):
    first = lexical.store_directory(tmp_path, tmp_path / "Store")
    assert first.parent.name == "lexical-index" and len(first.name) == 32
    assert first == lexical.store_directory(tmp_path, tmp_path / "Store" / ".")
    assert first != lexical.store_directory(tmp_path, tmp_path / "other")
    assert first.name == hashlib.sha256(lexical.canonical(tmp_path / "Store").encode("utf-8")).hexdigest()[:32]


@pytest.mark.parametrize("reason, code, text", [
    ("oversized", None, "A Chroma chunk exceeds the lexical text limit."),
    ("duplicate", None, "Chroma returned a duplicate eligible chunk ID."),
    ("limit", None, "The Chroma lexical index exceeds its size limit."),
    ("budget", "chroma_search_timeout", "The Chroma search exceeded its time limit."),
    ("changed", None, "The Chroma store kept changing during retrieval."),
    ("io", None, "The Chroma lexical index could not be created or read."),
    ("corrupt", None, "The Chroma lexical index could not be created or read."),
    ("busy", "busy", hybrid.ChromaAccessError.MESSAGES["busy"]),
    ("missing", "missing_collection", hybrid.ChromaAccessError.MESSAGES["missing_collection"]),
])
def test_index_failures_map_to_explicit_retrieval_errors(reason, code, text):
    error = hybrid._lexical_error(lexical.LexicalIndexError(reason), {"expected_id": None})
    assert isinstance(error, hybrid.RetrievalError) and str(error) == text
    assert getattr(error, "code", None) == code


def test_the_operation_timeout_covers_one_build_and_bounded_capture_retries():
    assert hybrid.CAPTURE_SECONDS == 90 and hybrid.LOCK_SECONDS == 15 and hybrid.MAX_CAPTURE_ATTEMPTS == 3
    assert hybrid.CAPTURE_PROCESS_TIMEOUT == (
        lexical.BUILD_SECONDS + 3 * (hybrid.CAPTURE_SECONDS + hybrid.LOCK_SECONDS) + 10
    )
