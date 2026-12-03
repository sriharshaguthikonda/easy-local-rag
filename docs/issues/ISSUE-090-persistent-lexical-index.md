# Issue #90: Persist the maintained Chroma lexical index

[Roadmap ledger](README.md)

**Status:** OPEN — maintained Chroma hybrid search exceeds its capture bound on a real 212,592-chunk collection; the reviewed packet merged through [PR #93](https://github.com/sriharshaguthikonda/easy-local-rag/pull/93) and a separate activation must merge before product edits.
**GitHub:** https://github.com/sriharshaguthikonda/easy-local-rag/issues/90
**Labels / priority:** `priority:P0`, `type:perf`, `type:bug`
**Dependencies:** Follow-up to the closed [#10](ISSUE-010-full-corpus-bm25.md) exception. The implementation base is the maintained tip `2a8749e28f8147be8e0f6266a473b79bd05f64ed` after the #16 merge. The [owner's request of 2026-11-30](https://github.com/sriharshaguthikonda/easy-local-rag/issues/90#issuecomment-7276335403) sequences it ahead of #16 while #2 remains open; #16 closed
through [PR #94](https://github.com/sriharshaguthikonda/easy-local-rag/pull/94) before this activation. The #11 embedding contract, the #7 reader guards, the #5/#13/#27 request and answer boundaries and the per-store lock stay in force. PostgreSQL migration and every #19–#25 gate are outside scope.

[Implementation packet](../superpowers/plans/2026-11-30-issue-090-persistent-lexical-index-implementation.md)

## Implementation slices

1. Keep one persistent FTS5 index per collection in the account's application-state directory, keyed by canonical store path and collection UUID. It uses the verified `unicode61` tokenizer and query shape, so rows, order and `bm25_score` equal the request-scoped implementation.
2. Treat the index as derived cache. Before every use, under the store lock, compare `(COUNT(*), max_seq_id)` of the collection's metadata segment with the revision stamped in the index. On a mismatch reconcile rows through a read-only attachment of `chroma.sqlite3`, guarded by the migration-catalog check and a native-API probe, with the supported paged API as fallback. The reader never writes to the Chroma store.
3. Build a missing index in two short lock holds with the FTS population unlocked, and publish it only if the revision is unchanged. Hold the lock for warm queries and small reconciliations only.
4. Run the pre-embedding validations in the calling process against the SQLite catalog and keep exactly one fresh capture process per search. The 90-second capture bound is unchanged; the one-time build has its own explicit budget and error.
5. Resolve GUI `filter_text` and metadata `where` eligibility from the index and the native `where` query instead of paging the corpus. Keep exact filtered vector ranking over the eligible IDs.
6. Replace internals-pinning tests with behavioural, equivalence and resource tests, and add a benchmark that reports cold, warm, post-ingestion and scale figures.

## Affected interfaces, files, and artifacts

- New `chroma_lexical_index.py` (read-only catalog view and persistent index) and `scripts/benchmark_chroma_retrieval.py`; `chroma_hybrid_retrieval.py` integrates them.
- `capture()` keeps the request-scoped implementation and remains the executable oracle for injected and in-memory collections.
- Public retrieval calls keep their signatures and output shapes: `search_collection`, `search_store`, `search_path_in_worker`, `self_test_query`, `ChromaSelection.validate_for_retrieval`, and through them `GUI_direct_search.py`, `GUI_chromadb_helper.py`, `context_retrieval.py`, `groq_lama_chromadb_RAG_ETTS.py`, `streamlit_groq_lama_chromadb_RAG_ETTS.py` and `offline_search.py`.
- Derived state lives under `%LOCALAPPDATA%\easy-local-rag\lexical-index\` (or `XDG_STATE_HOME`), never inside the Chroma store. It holds indexed document text for the account and is safe to delete at any time.

## Concrete actions

- Do not raise `CAPTURE_SECONDS`, `LOCK_SECONDS`, the chunk, evidence or index size limits.
- Do not add a runtime dependency, a service, a writer hook or a trigger inside `chroma.sqlite3`. Changes by uncoordinated writers in other processes must be observed from the store alone.
- Keep diagnostics free of document text. Errors name the cause and the index location, never indexed content.
- Treat an unreadable, corrupt or foreign-schema index as absent and rebuild it once; never serve a partial ranking.

## Verification

```powershell
python -m pytest tests/test_chroma_lexical_index.py tests/test_chroma_hybrid_retrieval.py tests/test_offline_search.py -q
python -m pytest tests -q
python -m py_compile chroma_hybrid_retrieval.py chroma_lexical_index.py scripts/benchmark_chroma_retrieval.py
python scripts/benchmark_chroma_retrieval.py --rows 25601 --check
```

## Performance acceptance adjustment

On the 212,592-row disposable Windows copy with Python 3.11.9 and Chroma 1.0.16, the candidate took 4.259–6.571 s for warm hybrid and 3.698–6.775 s for warm lexical across 20 queries per mode. The longest observed warm lock interval was 3.610 s. A second run using Python 3.12 reached 6.862 s and a 3.766 s lock interval. Polling can combine consecutive holds.

The fresh capture process, native store open and first Chroma access dominate warm query time. Keeping a fresh reader preserves isolation from independent writers. The measured limits leave headroom for process startup variation while keeping the current lock acquisition deadline.

- **P1 and P2:** Run 20 consecutive provider-free warm queries per mode through the maintained entry paths. Every query must complete within 8 s, with a nearest-rank 95th percentile of at most 7 s in each mode.
- **P5:** Individual warm lock holds must complete within 5 s. The incremental ceiling remains 10 s and every individual cold hold remains within the 15 s `LOCK_SECONDS` bound.

All other performance, correctness, privacy and recovery criteria from the issue apply. The final implementation receipt records the exact head and independent measurements.

## Closure gate, rollback, and commit boundary

- **Maintained-path closure:** criteria P1–P6, Q1–Q4 and R1–R4 in the GitHub issue hold with recorded evidence on synthetic collections of 25,601, 100,000 and 250,000 rows and read-only timings on the real store. The exact implementation head passes independent verification, and the request-scoped oracle agrees with the indexed path across every mutation kind.
- **Rollback constraint:** revert the #90 merge. The request-scoped implementation stays in the module, no Chroma content or evidence ID is rewritten, and deleting the derived index directory is always safe.
- **Commit:** `fix(#90): persist the maintained Chroma lexical index`.
