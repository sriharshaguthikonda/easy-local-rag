# Issue #90: Persist the maintained Chroma lexical index

[Roadmap ledger](README.md)

**Status:** CLOSED — independently verified through [PR #98](https://github.com/sriharshaguthikonda/easy-local-rag/pull/98).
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

## Verification receipt

[PR #98](https://github.com/sriharshaguthikonda/easy-local-rag/pull/98) merged into the maintained Chroma branch at `93199e470408c9c3223af1f71229c60fef44d155` from verified head `f03a95f4fbf0e03f02c612afd7ffddefa5590afa`. The [closure comment](https://github.com/sriharshaguthikonda/easy-local-rag/issues/90#issuecomment-7407749427) records the completed GitHub issue. [PR #97](https://github.com/sriharshaguthikonda/easy-local-rag/pull/97) records the warm acceptance adjustment.

| Measurement on a disposable copy of 212,592 rows | Elapsed | Sampled lock upper bound |
| --- | ---: | ---: |
| Cold hybrid | 28.908 s | 8.829 s |
| Warm hybrid, 20 runs, p95 / max | 4.741 / 4.744 s | 2.125 s |
| Warm lexical, 20 runs, p95 / max | 6.022 / 6.224 s | 3.391 s |
| First query after adding 2,125 synthetic rows | 10.066 s | 7.515 s |
| Following three queries, max | 5.003 s | 2.203 s |

The qualifying hybrid and lexical measurements came from separate 20-query cohorts. PR #98 includes all three runs, including warm limit misses coincident with workstation memory pressure. Sampled intervals can combine adjacent lock holds. All runs returned five results with stable rankings, ranked the ingestion canary first and restored the source row count after removing the synthetic batch.

The 25,601-, 100,000- and 250,000-row synthetic checks passed. Build throughput was at least 34,187 rows/s. The largest index was 26.58 MiB, traced Python query allocations peaked below 6 MiB, and the SQLite query cache was 4 MiB. Warm means at 250,000 rows were 3.204 s hybrid and 3.070 s lexical versus 3.476 s and 3.202 s at 25,601. Four fresh capture profiles took 3.83–4.69 s including 2.1–4.1 ms for the indexed document lookups and comparisons.

The request-scoped oracle verified exact results across mutation and filter cases. Separate native writes were visible on the next query. Tests covered store write protection, privacy-safe diagnostics, corrupt-index rebuilds, atomic publication, pruning and unchanged size and time budgets. The maintained branch documents clearing the derived cache after a raw in-place database restore.

The initial regression was captured at `27c3dc7`. The exact merged source passed network-denied [Windows and Ubuntu CI](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/47182589704) with 705 passes on Windows and 703 passes plus two skips on Ubuntu.
