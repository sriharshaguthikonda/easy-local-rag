# Issue #21 maintained Chroma evidence service and MCP

[Issue #21](https://github.com/sriharshaguthikonda/easy-local-rag/issues/21) | [Canonical plan](../../issues/ISSUE-021-thin-cli-service-client.md) | [Issue ledger](../../issues/README.md) | [Prior art](../../Research/landscape.yaml)

## Scope and base

The owner authorized this maintained Chroma slice on 2026-12-05 after the
#20 ingestion and #23 evaluation closeouts. Implement on the maintained GUI
branch from `5de07002de3c8d92de7158a50ceaa15f4f56db0e`. Merge the reviewed
packet to main and activate #21 in a separate ledger PR before writing
application code. The historical #21A/#21B dependencies still govern the
PostgreSQL successor. #2, production enrollment, full #22, full #27,
Chroma retirement and migration retain their gates.

Implementation preflight requires the merged packet SHA, a separately
merged activation PR on main naming #21 as the only active issue, and
`python scripts/validate_issue_ledger.py --repo sriharshaguthikonda/easy-local-rag`
passing on that main revision. Record both PRs and SHAs in the implementation
PR. The implementation and RED commits begin after this preflight.

## Architecture

The CLI and Streamlit already share `offline_search.search_documents`, and
the guarded search engine already handles native subprocesses, store
identity, recovery fencing, cross-process locking, persistent lexical
cache and evidence hydration. Extract a small raw evidence function in
`offline_search.py` and keep the existing CLI and Streamlit presentation
adapter and row shape. The function delegates to
`chroma_hybrid_retrieval.search_collection`. The existing #23 evaluator uses
`search_store` and shares the same persistent retrieval implementation.

Use the official Python MCP SDK 2.3.0 for framing and version negotiation.
A process launched by a trusted local host exposes one bounded evidence
tool over stdio. Operator flags select one existing store and collection.
The server binds to its existing collection identity on the first valid
call and retains that descriptor for the lifetime of the process. Pass the
`ChromaSelection` itself through `search_collection` on every call. This
carries the original request path, collection ID, and SQLite file identity
to the guarded worker. Keep the selection after a changed or recovery error.
Guarded searches detect replacement and recovery. The process serves no network
endpoint. Use the SDK's lower-level tool handlers for strict argument
validation and static, structured tool errors. Keep the dependency in a
locked optional MCP extra.

## Evidence contract

- Entry point is `python rag_mcp.py --store ABSOLUTE_PATH --collection NAME`.
  An optional paired `--embedding-model` and `--embedding-digest` enables hybrid
  queries for that model. Accept an ordinary absolute local path and reject
  UNC and device paths. Keep the requested path so the existing alias guard
  detects retargets. The launcher alone selects the corpus.
- `search_evidence` takes a nonblank query up to 2,000 Unicode characters,
  a strict integer limit from 1 to 10 (default 5), and mode `lexical` or
  `hybrid` (default lexical). Reject unknown fields and invalid types before
  accessing storage. Lexical retrieval skips all model calls. Hybrid uses
  the shared candidate window, lexical and vector weights of one,
  and the existing digest-verified loopback Ollama embedder after the
  existing collection/embedding guard. Close the embedder in a finally block.
  No generation, rewrite, corpus writes or arbitrary file reads are exposed.
- Return a versioned object with mode and ranked hits. Each hit contains
  rank, a stable per-collection opaque evidence ID, a source basename of up to
  240 characters, the first 2,000 characters of chunk text, and a truncation
  flag. Derive the opaque evidence ID as the lowercase SHA-256 of the UTF-8
  compact ASCII JSON array `["easy-local-rag-evidence-v1", collection UUID,
  chunk ID]`. The same collection and chunk retain their reference after
  restart. A replacement collection has a different namespace. The digest
  identifies evidence. The tool has no read-by-ID operation.
  Serialize the object as compact UTF-8 JSON, and use the exact JSON as
  fallback text. Measure the structured JSON plus the JSON-encoded fallback
  string so the escape overhead counts toward 512 KiB. Under the per-field
  limits this cap is redundant for valid Unicode. Return a static retrieval
  error when encoding fails or the cap is exceeded; do not reorder hits.
  Hosts can use the text representation when they cannot render structured
  content. Evidence is untrusted and may contain private text or instructions. Exclude metadata,
  absolute paths, raw chunk IDs, vectors, logs and provider details from
  the response envelope. Duplicate basenames remain distinguishable by
  evidence ID. Evidence IDs identify chunks and do not imply answer
  validation or provide an arbitrary-ID read capability.
- A no-match result is success with an empty hit list. Use safe, versioned
  tool errors for invalid arguments, Chroma access and recovery, busy,
  embedding contract, local embedding availability, and retrieval failures.
  An unknown tool returns JSON-RPC invalid params (`-32602`).
  Invalid or unavailable requests never include echoes, native output,
  endpoint diagnostics, or tracebacks. List tools without opening Chroma.
  Stdout carries protocol messages only.
- Admit at most one retrieval at a time per MCP process. Return busy
  immediately for overlapping searches and retain the slot until the
  underlying call returns after client cancellation. Retain the existing
  guarded subprocess timeout and cross-process Chroma lock. Local derived
  cache and lock files can be updated by evidence search. Session end
  discards the selected identity. Reuse the engine's time allowances for a
  cold index build and bounded capture retries. Client cancellation suppresses
  the reply while a native operation finishes within its existing deadline.
  The host account grants local OS access. Register the server only with a host allowed to read the entire selected collection, because repeated
  searches can reveal different portions and the host may forward results
  to a remote model. Keep credentials out of the launch configuration.

## Design review

Ornith traced the shared application search path and evaluated reuse of the
pinned SDK and established tool allowlisting and shared-search patterns. An
independent public-spec ChatGPT review identified compatibility across both
protocol eras, launch-scoped authority, and cancellation ownership as release
gates. Both SDK v2 and Inspector completed a preliminary Windows stdio probe
against an isolated SDK example. Application interoperability is verified
separately against the maintained implementation.

The GSD checker required explicit identity propagation, a shielded single
executor future, a byte-level output bound, and immutable activation evidence.
The plan specifies these and the lower-level API. A CPython 3.11 environment
resolved the pinned SDK with the maintained dependencies and passed
`uv pip check`. The lower-level server probe passed real stdio tool listing
and invocation with the v2 SDK.

## Execution and verification

1. **RED tests.** Own `tests/test_rag_mcp.py`. Before application edits,
   start the real module with the MCP 2.3.0 client using
   `Client(StdioServerParameters(command=..., args=...))`. Verify discovery
   with a missing store, read-only annotations, strict input errors, missing
   store versus no results, and lexical parity on a synthetic native
   collection. Use the locked application environment with only the tested
   SDK added for RED. Assert the new module or behavior causes failure, then
   commit the tests. Extend fixtures with Unicode, private metadata, path-like
   IDs, replacement, alias retargeting and recovery scenarios before sign-off.
   Assert reference stability across a second server launch, distinct IDs
   for duplicate basenames, and the combined UTF-8 size bound.
2. **Shared service.** Own `offline_search.py`. Add
   `search_evidence(collection, query, limit=5, *, where=None,
   embedding_model=None, embed=None)` and pass through the guarded records
   from `search_collection`. Use the existing lexical behavior and equal
   weights for the opt-in hybrid profile. `search_documents` maps the existing
   CLI/Streamlit fields from that function exactly as before. Leave the
   app's rewritten generation retrieval and citation validation as they are.
   Run the offline CLI, Streamlit, hybrid and embedding-contract regressions.
3. **MCP adapter and packaging.** Own `rag_mcp.py`, `pyproject.toml`, `uv.lock`,
   the setup workflow and maintained user documentation. Install
   `mcp==2.3.0` only through the locked `mcp` extra. Use
   `mcp.server.Server(name, on_list_tools=..., on_call_tool=...)` and
   `mcp.server.stdio.stdio_server()`, calling
   `server.run(read, write, server.create_initialization_options())`.
   The `create_server` factory defines the exact tool schema and returns
   the SDK server. Publish `schema_version: 1`, `mode` and `hits` for
   success, and `schema_version: 1` with `error.code` and `error.message`
   for failures. Report failures in `CallToolResult.is_error`. The SDK
   handles protocol negotiation, framing and errors for invalid MCP
   envelopes. Validate tool arguments and errors in the adapter itself.
4. **Resource ownership.** In the async handler reject an active executor
   future immediately. Submit one synchronous service call using
   `asyncio.get_running_loop().run_in_executor`, store that future before
   awaiting, and await it with `asyncio.shield`. A cancelled handler cannot
   cancel or release the future. Clear eligibility only once it is done.
   The event loop remains available for discovery while the thread works.
   Normal process shutdown waits for the existing bounded native work.
   Test deterministically with an event-blocked service call, cancel the
   waiter, observe busy on the second call, release the event and verify a
   subsequent search can finish. Exercise recovery and replacement on
   disposable native stores alongside the existing concurrent writer tests.
5. **Verification.** Run `uv sync --locked --all-extras --group dev` and
   `uv pip check`. Set `PYTHONPATH` to the absolute `tests/egress_guard`
   directory, `PYTHON_DOTENV_DISABLED=1` and `QT_QPA_PLATFORM=offscreen`. Run
   `uv run --no-sync python -m pytest tests -q` and
   `uv run --no-sync python -m py_compile rag_mcp.py offline_search.py
   streamlit_app.py rag_gui.py GUI_direct_search.py`. Verify the live issues
   with `gh issue list --repo sriharshaguthikonda/easy-local-rag --state open`. Run the
   frozen #23 fixture before and after at the baseline digest. Require
   identical ordered ranks and metrics across all four profiles and record
   host timing separately. Compare MCP results with the shared service in
   lexical and hybrid modes against the same disposable collection.
   Test stdio with the official Python SDK client in modern discovery mode
   and MCP Inspector's TypeScript client using the legacy handshake. Check
   listing, structured and text output, UTF-8, error handling, and process
   cleanup. Run hybrid against the installed local Ollama model. Require a
   mismatched digest to fail without a successful retrieval.
6. **Review and release.** Resolve substantive independent code review
   findings and get independent verification on the final head. Merge the
   maintained implementation PR after Windows and Ubuntu setup and secret
   checks. Record immutable receipts in the canonical packet and ledger and
   release the slot. Keep the historical GitHub issue open for its PostgreSQL
   gates.

## Rollback

Remove the local MCP server registration. Existing Chroma collections and
the derived lexical cache remain usable with the maintained clients.

## Implementation receipt

- The reviewed packet [PR #108](https://github.com/sriharshaguthikonda/easy-local-rag/pull/108)
  merged as `a7abca17d92d7bf1aaf2651d966620b888899772`. Separate activation
  [PR #109](https://github.com/sriharshaguthikonda/easy-local-rag/pull/109) merged
  as `da885a7e973879c09ff9b69a301a576192ab8985`. The maintained base was
  `5de07002de3c8d92de7158a50ceaa15f4f56db0e`. Both real-subprocess tests at
  RED `ac262451e560aa6e9aa94ce19ee43051dd2df683` failed at the absent MCP
  entry point before implementation.
- Implementation [PR #110](https://github.com/sriharshaguthikonda/easy-local-rag/pull/110)
  merged to the maintained branch as `1ab2c9023f5c22c681b101bc03e98a5e8e5d91a4`.
  Its tree matches the independently verified head
  `554c988744d25d00150cec38b6dd8f06bb567d6d`. Code review identified an
  ambiguous embedding-contract error and missing boundary tests. The final
  head distinguishes `embedding_contract` from `hybrid_unavailable` and
  covers alias retargeting, collection replacement, recovery fencing, the UTF-8
  output bound, and busy admission after cancellation.
- Ornith passed seven focused tests and a separate verifier passed eight.
  The local full suite passed 757 tests with Python egress blocked. The
  pre-change local baseline passed 748 tests and had two timing-sensitive TTS
  failures that passed on an isolated rerun. Python compilation, the lock check,
  and `uv pip check` passed. The network-denied [maintained setup run](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/47557255885)
  passed 757 on Windows and 755 with two skips on Ubuntu. The
  [secret scan](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/47557255901) passed.
- On Windows, MCP Python SDK 2.3.0 negotiated `2026-07-28`. MCP Inspector
  CLI 0.21.0 completed the legacy handshake. Both used actual stdio with
  disposable Chroma stores. The probes exercised tool discovery, structured
  and text result parity, UTF-8, opaque references, response metadata
  filtering, and process cleanup. Ranked evidence matched the shared service
  on three queries in each mode. Hybrid used installed loopback Ollama
  `mxbai-embed-large`. An all-zero digest returned `embedding_unavailable`.
  An unknown tool returned `-32602` without a request echo.
  [Installation and client configuration](https://github.com/sriharshaguthikonda/easy-local-rag/blob/1ab2c9023f5c22c681b101bc03e98a5e8e5d91a4/docs/mcp-evidence.md).
- The frozen #23 run matched the baseline manifest, ordered ranks, and metric
  summaries for 35 documents and 23 queries in each of four profiles.
  Input SHA-256 `4621f5a703be9b7d3490e58a883ca29c52ca2f5e6521635e107033964fe481e0`,
  model digest `468836162de7f81e041c43663fedbbba921dcea9b9fefea135685a39b2d83dd8`,
  and vector digest `982777e23737a2f770c28429964dfb0467087b1ee86beef63aadbfd5a3b489d9`
  matched. Observed baseline to final warm p95 was 3.346 to 2.605 s
  lexical, 3.578 to 2.721 s vector, 3.294 to 2.510 s hybrid, and 3.372 to
  2.631 s hybrid-vector-heavy. The first lexical call took 2.444 to 3.154 s.
  Timings represent one host measurement. The report SHA-256 values were
  `89e5bd4a63c14e1982b2e5f886e728d5336e19e1e5f0e98c9fa0f764a89781a5` (baseline)
  and `88551136c1b776e380acba32f61433b195532030e588f072b40903f11d360fa7` (final).
- The maintained slice is complete. Live issue #21 retains the historical
  PostgreSQL #21A/#21B milestones, and the independent #2, full #22, full #27
  and #25 gates retain their ledger states. Verification used synthetic
  evidence only. Production enrollment and corpus verification remain pending.
