# Issue #20 maintained Chroma ingestion

[Issue #20](https://github.com/sriharshaguthikonda/easy-local-rag/issues/20) | [Canonical acceptance](../../issues/ISSUE-020-deterministic-ingestion.md) | [Issue ledger](../../issues/README.md) | [Prior art](../../Research/landscape.yaml)

## Scope and sequencing

Implement on `GUI-BM25-hyb-kkro-tkn-lmt-synms-mon-chngs-streamlit-chromadb-docs` at base `93199e470408c9c3223af1f71229c60fef44d155`. The owner authorized a maintained-Chroma slice on 2026-12-04 after #7, #10, #11, #12, #13, #16 and #90. This continues the installed app and the current retrieval and embedding contracts. This is a separate maintained-Chroma exception. #19A/#19B and PostgreSQL #20A/#20B retain their ordering and tombstone gates, as do production enrollment, #2 and unrelated cleanup. Here only the new tool's positively owned, superseded chunks or explicitly pruned missing-source chunks can be physically deleted. Merge this reviewed packet to main and merge a separate activation PR before product changes.

## Current maintained callers

| Path at the frozen base | Working behavior | Gap |
| --- | --- | --- |
| `Text_embeddings_to_chromadb_python.py:41-122,137-235` | Preflights a snapshot against an exact five-column schema and checksum-matched v1 model/dimension sidecar. Writes through a guarded Chroma client with explicit vectors. | Bulk append consumes already embedded CSV. Duplicate filtering is per batch. It cannot reconcile filesystem versions. The legacy CSV generator emits no accepted sidecar. |
| `monitor_file_changes_update_chromaDB.py:41-68,112-198,209-280` | Explicit HTML root, initial recursive scan, create/modify events, guarded per-batch adds, local Ollama. | Chunk-text-only IDs lose duplicate sources. Edits leave old chunks behind. Moves and deletes have no lifecycle. Partial embedding can publish part of a file, and the temporary vault is rewritten independently of Chroma. The watcher imports a legacy GPU helper and can log chunk text. |
| `Vault_json_creation_from_HTMLs.py:65-178`, `vault_store.py:24-167` | Standalone file-based HTML build with an atomic merge that preserves the legacy vault shape, unknown fields and order. | Its Punkt chunker and cleaned-text hash differ from the watcher. It neither resolves missing files nor serves as a reliable Chroma ingestion checkpoint. |
| `Semantic_chunking.py:57-135`, `Generate_embeddings.py:93-100,181-203`, `Combine_Semantic_chunks_with_embeddings.py:88-101` | Kept as legacy utilities per the maintained entry-point ADR. | Append-mode JSON, vector files and CSV interchange are an unnecessary chain for the maintained corpus. They cannot establish current source or embedding provenance. |
| `chroma_hybrid_retrieval.py:477-699`, `chroma_lexical_index.py:627-723` | Guarded fresh capture and native/lexical confirmation on the current Chroma correction watermark. The cache is derived and safely rebuildable. | Source-level publication needs its own recovery boundary. The cache can correctly mirror a partly published Chroma update unless the application fences it. |

Existing CLI commands, environment options, vault fields, CSV shape, stored row IDs and exact model-label admission remain compatible. The new route removes the intermediate document-to-vault-to-vector-to-CSV chain for its own inputs. It does not infer an adoption or deduplication decision for a previous import.

## Architecture

Use the native Chroma API for versioned owned records. Reuse the installed Beautiful Soup and semantic-text-splitter, and lock pypdf and python-docx in the ingest extra for page and document-body extraction. A file inventory is the authority for reconciliation. An explicit invocation provides a complete scan and works after downtime. The CSV importer, atomic legacy vault writer and existing HTML monitor retain their commands and data semantics for prior users. The new ingestion route owns its own chunks. Without positive ownership evidence it does not migrate or delete existing legacy rows.

Keep parsing and splitting independent of storage and embedding. `ingest_documents.py` handles source discovery, extraction and chunking. `chroma_ingest.py` handles the CLI, local embedding and filesystem-to-collection reconciliation. `chroma_ingest_native.py` verifies and applies native mutations and replay, and `chroma_ingest_state.py` stores the pending record. The reader fence uses the existing `chroma_hybrid_retrieval.store_lock`. The native worker reuses the #7/#11 store identity and writer-admission checks, and Chroma's revision drives the existing #90 lexical update path.

### Command and resource limits

- `chroma_ingest.py scan ROOT [--include GLOB] [--exclude GLOB]` parses a bounded inventory without opening Chroma or an embedding client. `sync ROOT --store PATH --collection NAME --embedding-model MODEL` additionally accepts `--dry-run` and `--prune`. A separate `recover --store PATH` replays the already selected target without opening source files or contacting a provider. The existing writer paths retain their create and enrollment contracts; the new writer opens an existing compatible collection.
- Accept dot extensions case-insensitively and match explicit glob patterns on POSIX-style root-relative paths. Use UTF-8 with optional BOM, normalize line endings and reject invalid input. Use the locked Beautiful Soup HTML parser, pypdf 7.2.0 and python-docx 1.2.0. Skip OCR, encryption and formats outside the listed supported extensions. Bound input to 16 MiB, normalized text to 2 MiB and chunk count to 1,024 per source, keeping existing data for an oversized source. Use the pinned splitter with a 1,200-character maximum and 100-character overlap.
- Use the locked `httpx` client for Ollama. Read the full response from `/api/tags` to validate the selected local tag, including remote-model fields. Send text to the same `POST /api/embeddings` endpoint used for maintained queries. Both requests use literal loopback and disable proxy inheritance and redirect following. Validate vectors for count, shape and finite values before publishing a recovery record. Embedding failures leave the corresponding source unchanged.
- Bound native operations to 128 chunks per call or the native client limit, whichever is smaller. Never pass source content or embeddings in process arguments, diagnostics or repository artifacts. The local recovery record is sensitive data while it exists. Treat the state directory as private and keep it distinct from the rebuildable lexical cache.

The command prints one JSON object per invocation to stdout. Scan emits
`files`, `chunks` and `errors` counts. Sync emits count keys `unchanged`,
`added`, `replaced`, `renamed`, `pruned`, `retained` and `errors`. Dry run
emits planned counts without contacting the embedder or mutating Chroma.
Recover emits a `recovered` boolean. A failed command also emits a static
`error` code, exits 1, and omits source contents, absolute paths and raw
provider errors from diagnostics. Argument errors exit 2. Pending recovery
blocks normal sync and maintained readers with `recovery_pending`. The
absolute `file_name` stays in local Chroma and is subject to the existing
retrieval/provider policy. The new CLI sends only extracted text to the
verified local embedding transport.

### Source contract

- Use an explicit root, optional repeatable include and exclude globs, and an explicit store, collection and model for writes. Discover regular UTF-8 text and Markdown, HTML, text PDF and DOCX in sorted root-relative order. Do not follow symlinks, junctions or special files. Do not process paths resolving beyond the root. An unreadable root or incomplete traversal prevents pruning.
- SHA-256 hashes raw bytes. The stable root key binds the canonical root path and directory identity so a changed mount cannot be interpreted as deletion of an existing corpus. Source IDs derive from the root key and normalized relative path for new sources. Version IDs bind source ID, raw hash and parser name, version and options. Chunk IDs additionally bind the splitter name, version and options, local locator, offset, ordinal, source chunk count and normalized text hash. Existing chunk identity is deterministic for identical input and settings.
- Retain independent provenance for each same-content path. Preserve IDs for an unambiguous missing/new same-hash pair using the same parser and chunker in the same root and use native metadata-only updates. Treat ambiguous pairs as independent sources. Handle reuse of a prior path without conflating it with a renamed source. Persist relative locators plus format-specific provenance. PDF chunks keep 1-based page numbers, HTML keeps section provenance, DOCX keeps body-block provenance and every chunk keeps normalized character offsets within its locator.
- Skip unchanged source bytes and parser/chunker versions without re-embedding or mutating Chroma. Invalid encoding, unsupported protected PDF, malformed data, empty parsed text, partial scan or an unstable read cannot supersede healthy chunks. Cap source bytes, normalized output, per-source chunks and embedding batches. Record warnings as bounded codes or counts in normal output.
- Retain the existing `file_name` and `modification_time` fields. Additional ingestion metadata uses namespaced keys and supported Chroma scalar types. Embeddings remain vectors generated separately through the existing local-model contract. Avoid logging content, document identifiers, paths and provider error bodies.

Offline module interface: `scan_sources(root, includes=(), excludes=())`
returns a stable inventory of `SourceFile` values with root scope, relative
path, file identity, modification time, raw SHA-256 and pipeline stamps. Each
successfully discovered path remains in the inventory even when fingerprinting
fails, so failure cannot imply absence. `prepare_source(source, source_id)`
reopens the explicit file, verifies its fingerprint, and returns versioned
chunks with text and locators. Invalid files produce a bounded error.
For source and chunk versions, use SHA-256 of compact UTF-8 JSON arrays with
fixed field order. Preserve `file_name` as the original absolute source
locator for the existing client field and store the component's relative
locator in namespaced metadata. In aggregate diagnostics report only counts
and static error codes.

The exact Chroma metadata schema for owned rows is:

| Field | Type and meaning |
| --- | --- |
| `elrag_ingest_v` | Integer 1. |
| `elrag_root`, `elrag_source`, `elrag_version`, `elrag_sha256`, `elrag_chunk_sha256` | Lowercase hexadecimal SHA-256 for the root key, source ID, source version, raw bytes and normalized chunk text. |
| `elrag_path`, `elrag_parser`, `elrag_splitter`, `elrag_locator` | POSIX-style relative path, parser stamp, splitter stamp and source location string. |
| `elrag_ordinal`, `elrag_offset`, `elrag_end` | Zero-based chunk ordinal and half-open Python Unicode character offsets within the normalized locator. |
| `elrag_chunk_count` | Total chunk count for the source version. Reuse requires a complete, contiguous ordinal set. |
| `file_name` / `modification_time` | Absolute local path as a string for desktop file opening and a finite mtime in seconds. A touch with identical bytes and same path/pipeline leaves both the stored mtime and the collection revision unchanged. |

UTF-8 JSON arrays with `ensure_ascii=False` and compact separators feed the
hash in the exact order below. Root path uses a strict physical resolution
with platform normcase. Relative paths preserve exact Unicode and use
platform normcase only for identity and comparisons. Distinct POSIX Unicode
names remain distinct. Reject ambiguous normalized keys and paths without a
valid UTF-8 representation.

- Root: `["elrag-root-1", canonical_root, st_dev, st_ino]`.
- Source: `["elrag-source-1", root_key, normalized_relpath, salt]`.
  Start salt at 0. Increment only for collisions with already owned source IDs,
  including reuse of a renamed source's old location.
- Source version: `["elrag-version-1", source_id, raw_sha256, parser_stamp]`.
- Chunk ID: `["elrag-chunk-1", source_version, splitter_stamp, locator, ordinal, chunk_count, offset, end, chunk_sha256]`.
- Normalize parsed text using CRLF/CR to LF with no Unicode composition.
  Preserve order. PDF locators are `page:N`, DOCX locators `block:N`, HTML
  locators `section:N` (one-based document order), and text `text:1`. HTML
  section labels and DOCX body block types may be additional local string
  metadata; they do not change offset units. The parser stamp is
  `format:adapter-1:package-version` (builtin text uses version 1). The
  splitter stamp is `semantic-text-splitter:0.27.0:1200:100:trim-false`.

The supported extensions are `.txt`, `.md`, `.markdown`, `.htm`, `.html`,
`.xhtml`, `.shtml`, `.dhtml`, `.pdf` and `.docx`. Exclude globs take
precedence over include globs. An absent previously owned path is eligible
for pruning only if it would match the same current scope, the root
identity still matches, and the current traversal completed without errors.
An existing path with an invalid or empty parse, denied read, unstable
fingerprint, non-regular replacement or filtered name never authorizes
pruning. An empty root needs the same successful inventory and explicit flag.
After embedding, the guarded native worker checks the source fingerprint and
the scan-time root immediately before recording the operation. It also checks
that the old path is still absent for a move or prune. A stale update leaves
the existing rows intact. A reappearing path blocks prune or downgrades a
planned move to an independent add. Recovery uses the committed operation and
works independently of the current filesystem.

### Reconciliation and recovery

- Inspect owned records using exact scope and verify ownership again at mutation time. Refuse ID collisions and collection or store identity changes before writing. Replace one source at a time by upserting prepared deterministic IDs, then deleting only verified superseded IDs. Default to retaining missing sources, with explicit pruning only after a complete scan and only for the current root's owned, in-scope IDs. Check that each candidate remains absent just before preparing its delete. Excluded paths cannot become deletion candidates. A preview reports planned counts without changing source, Chroma or lexical state.
- Use a private SQLite recovery file per canonical store in the established application-state directory. SQLite is used only for the pending record. Chroma owns all live source metadata. Use SQLite user_version 1 and one keyed row in pending(id INTEGER PRIMARY KEY, payload TEXT NOT NULL, sha256 TEXT NOT NULL), with id=1. Bound the UTF-8 payload to 128 MiB, hash it and check integrity on replay. Recovery is idempotent and does not depend on a persisted per-batch cursor. Commit the exact target identity, expected preconditions, IDs, documents, metadata, vectors and delete IDs before the first native write. Use a rollback journal with `synchronous=EXTRA` and `secure_delete=ON`; a malformed state file fails closed. Keep at most one incomplete source per store. Recover without source files or the provider, and clear the row only after a native read confirms every planned ID, its source/version and exact metadata, replacement document hash and vector dimension, and the absence of every deleted ID. For renamed records check IDs and metadata with vectors left intact. Treat ordinary filesystem deletion and SQLite secure deletion as local retention controls without promising secure erasure.
- The shared store lock checks for incomplete ingestion after acquiring the lock. Put lexical scope and its fallback marker behind the fence. Move derived directory/manifest setup into the first existing `lexical.ensure` lock hold. Keep FTS population outside that lock and retain the revision recheck before publication. The explicit recovery path can bypass that check under the same lock. Readers and other maintained writers must fail cleanly while a journal is pending. Never hold the lock during filesystem traversal, parsing or embedding. Native inventory, apply and recover reuse the subprocess protocol in `chroma_hybrid_retrieval._run_operation` and get a fresh client under the store lock. Apply compares the source's exact preflight ownership and version to current native records, verifies all proposed IDs are absent or owned as expected, and checks the collection UUID, underlying database identity, model label and vector dimensions. Replay accepts the expected pre-write or already-applied state only. A conflicting record blocks recovery without touching foreign rows. Journal deletion is separate from deleting the derived index.
- Publication gives atomic visibility to cooperating same-account maintained readers. External Chroma programs and differing application-state roots do not share that boundary. The unreferenced `GUI_workers.ChromaDBSearchWorker` has no maintained caller. Keep its injected-object test path and reject persistent handles before its direct query to avoid a bypass. Upsert, rename, supersession and prune must be observable by the next maintained search through the existing #90 revision mechanism. Mere preparation and unchanged runs do not invalidate the index. Keep the existing cache schema, retrieval limits, ranking and fallbacks.

## Review decisions

The independent public architecture review validated native metadata-only
rename behavior and flagged stale plans, ID collisions, false deletion,
journal privacy and recovery when the provider is offline. This packet
requires exact replay data, one durable pending record, source and collection
preconditions, read fencing, and complete in-scope discovery before deletion.
The independent caller review also identified lexical setup before its first lock and the dormant direct-query worker; the fence applies to both. Retain the established exact model-label guard and check local installation;
historical collections do not attest to the digest of the model that created
their old vectors. Verify the current provider and dimensions while leaving
that historical limitation visible. A new persistent ownership index would
compete with the native source metadata and adds no needed transaction
boundary.

Post-write verification compares the published vectors in Chroma's float32
representation. Metadata readback permits one floating-point step for
`modification_time` because Chroma 1.5.9 can round that value on serialization.
IDs, ownership, source and document hashes, and all other metadata remain exact.

## Verification and commit boundaries

1. Commit failing regressions for source identity and offline parsing, lifecycle and actual CLI, interrupted replay and reader fencing. Record the initial failure and exact command. Use only synthetic fixture bytes, embeddings, private state and Chroma stores.
2. Implement the offline source scan and bounded adapters with recorded parser versions. Add only parser dependencies to the existing locked ingest profile. Implement the guarded native reconciliation and document the supported command, ownership, failure/recovery and rollback procedure.
3. Run `uv run --no-sync python -m pytest tests/test_chroma_ingest.py tests/test_ingest_documents.py -q`. Cover unchanged hashes, offline no database writes, Unicode and malformed inputs, HTML sections, PDF pages, DOCX body, same-hash copies with the original present, ambiguous and unique renames, path reuse, source/parser/chunker identity changes, incomplete scan, embedding/parse failure, ownership checks, interruption before and between native calls, journal replay, competing writers, foreign-ID collisions, disk or journal failure, process termination between native calls, recovery after source removal, and changed/recreated collection refusal.
4. Under `tests/egress_guard` run `uv run --no-sync python -m pytest tests -q`. Compare indexed and request-scoped ranking after insert, rename, update and prune. Compare store revision and cache reuse on the no-op path. Verify lexical/oracle parity after copy and ambiguous changes and unchanged parity on failed parse. Test input/embedding failures, excluded and inaccessible paths, and complete empty roots under prune. Verify literal loopback, proxy and redirect denial, unavailable local tags, protected state permissions and sanitized failures. Verify mixed owned/unowned records and #7/#11 entrypoint and concurrency behavior. Run `uv pip check`, compile edited modules and run the #90 synthetic benchmark at 25,601 rows. Include a bounded ingestion timing sample.
5. Independently review and verify the exact implementation head, including the locked Windows and Ubuntu setup jobs. Record the maintained implementation merge, tested head, failure/replay receipt, performance and residual limits in this packet and the canonical ledger. Keep the original migration work open if its immutable handoffs remain pending.

## Implementation receipt

- [PR #102](https://github.com/sriharshaguthikonda/easy-local-rag/pull/102) merged into the maintained branch on 2026-12-05 at `bcf84f110ea779e0dc461be4578d28b0cd0748c7`. The merged tree matches reviewed and tested commit `830664a67774b2d9ac7d8e299a8a2d97d0ccd189`. Independent review covered shared-store fences, final source rechecks, replay and the Windows ACL follow-up.
- Locked setup and the full regression suite with external Python networking disabled passed on [Windows (735 passed)](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/47364525491/job/145150601554) and on [Ubuntu (733 passed, two Windows-only skips)](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/47364525491/job/145150600923). The [secret scan](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/47364525291/job/145150599956) passed.
- The initial journal and lifecycle regressions were committed before their implementations in `be03023` and `0ca74de`. The product uses four modules and the existing guarded native Chroma process. It leaves legacy rows with their existing ownership and retrieval semantics. Later regressions check missing trailing chunks, rename ambiguity, forged chunk-count metadata and source changes between scan and publication.
- Windows CI reproduced native access violations in the [test oracle](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/47357488024/job/145125788621) and [legacy-row fixture setup](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/47358592967/job/145129673107). All raw ingestion fixture operations now use fresh native subprocesses, matching the #90 oracle isolation pattern.
- The [next Windows run](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/47359999683/job/145134666368) exposed a private-state ACL failure. A local regression pre-seeded an explicit `Users` grant and reproduced the failure. Initialization now replaces the directory ACL with protected rules for the current token user and LocalSystem before SQLite writes content. The regression checks both the new directory ACL and the database file's inherited permissions. [Windows ACL replacement API](https://learn.microsoft.com/en-us/dotnet/api/system.io.directory.setaccesscontrol?view=netframework-4.8.1)
- A native child exited with status 73 after upsert and before deletion. Normal maintained operations were fenced. Explicit recovery finished the write after the source was removed, then became a no-op on the next invocation. A separate test dropped and recreated the collection under the same name. Recovery refused the replacement and preserved both the sentinel and the pending record.
- The 25,601-row synthetic #90 benchmark with `--check --verify-ingestion --runs 3` passed on `830664a`. It measured 2.516 s cold, 2.371 s after ingestion, 2.355 s mean warm hybrid and 2.331 s mean warm lexical retrieval. The FTS index occupied 2.6 MiB. These are local timing samples under the active host load.
- A real loopback Ollama smoke test used synthetic TXT, Markdown, HTML, PDF and DOCX sources in a temporary 1,024-dimensional collection. Preview planned five adds in 4.375 s, sync added five in 16.938 s, and repeat sync found five unchanged in 3.656 s. Maintained lexical search returned all four documents containing the query term. The smoke test used a disposable collection.

### Residual limits

The command runs on explicit invocation. Scanned PDFs require separate OCR,
and the legacy watcher and CSV importer retain their existing behavior. Legacy
rows remain outside the sync command's ownership. Existing labels and vector
dimensions can establish compatibility, while historical model digests are
unavailable. A source publishes under one shared-store lock after preparation.
Readers and other writers using the same application-state directory honor
the fence. External Chroma clients or separate state directories can bypass it.
The source filesystem and Chroma do not share a transaction. An external
editor can still make a change after the final check and the next sync
reconciles it. If the collection identity changes with a pending operation,
recovery stays fenced. Resolve pending operations before restoring or replacing
a store. Replay requires the original collection and database file identity,
which a copied backup may not preserve. The no-op path validates owned chunk
metadata and completeness without a full document or vector integrity scan.
Owned metadata is fetched in pages and kept
for reconciliation. Its memory use grows with owned rows, and each changed
source incurs native worker startup.

## Rollback

Resolve any pending journal using the installed recovery command before reverting this slice. Keep the prepared source inputs and a verified local store backup for managed updates and pruning. Reverting the implementation does not undo completed mutations. Raw Chroma restores follow the existing #90 procedure for clearing the derived cache. Legacy IDs and layouts are untouched by the new route.
