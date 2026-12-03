# Maintained Chroma lexical cache

Hybrid retrieval keeps a derived per-collection lexical cache outside the
Chroma store. The cache improves repeated full-corpus lexical searches while
the Chroma database remains the source of truth.

## Location and data handling

On Windows the cache is under `%LOCALAPPDATA%\easy-local-rag\lexical-index`.
On Linux it is under `$XDG_STATE_HOME/easy-local-rag/lexical-index`, or
`~/.local/state/easy-local-rag/lexical-index` when `XDG_STATE_HOME` is unset.

The cache contains indexed document text. Protect it with the same account and
device controls used for the local Chroma corpus. It is safe to delete the
`lexical-index` directory while the application is stopped. The next retrieval
rebuilds it from Chroma. Retrieval also rebuilds a damaged or incompatible
cache. Cache
removal is ordinary filesystem deletion. Deleted text can remain in cache
pages until SQLite reuses them.

Each hybrid search uses one fresh Chroma capture process. On Chroma 1.0.16,
retrieval refreshes changed documents by sequence and checks for deleted IDs.
It uses a full document comparison when the sequence cannot be trusted.

After an in-place Chroma database restore, remove its derived cache before
restarting the application. A restore can preserve the collection revision
and database file identity.

## Benchmark

Use synthetic data for repeatable functional and scale measurements. Run the
command at 25,601, 100,000, and 250,000 rows, then compare the warm hybrid
means. The 250,000-row result must be at most four times the 25,601-row result.

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_chroma_retrieval.py --rows 25601 --check --verify-ingestion
```

The command reports timing aggregates, measured build throughput, Python
allocations, the SQLite query-cache budget, and the derived index size. It
uses synthetic vectors without a provider.

For corpus timing, first prepare a **disposable copy** of the Chroma store.
Add a file named `.easy-local-rag-benchmark-disposable` at the copy's root and
choose a new state directory outside the copy. Chroma can update its native
bookkeeping when a fresh reader opens a collection. Keep the original store
outside the benchmark entirely.

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_chroma_retrieval.py `
  --store C:\prepared-copy\chroma --collection collection_name --query "known query" `
  --state-dir C:\isolated-state --verify-ingestion
```

With `--verify-ingestion` the runner adds one synthetic row to the marked
copy and checks that the next search returns it. The output omits corpus
text and result identifiers. Use separate state directories for separate
cold runs. The lock probe needs samples before its results can serve as
lock-hold evidence. Polling can group adjacent holds into one observed
busy interval.
