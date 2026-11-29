# Issue #7: Lazy-initialize Chroma for fresh installs

[Roadmap ledger](README.md)

**Status:** CLOSED for the maintained ChromaDB scope. The owner approved a one-time exception on 29 November 2026 after the LM Studio exception completed. The [implementation plan](../superpowers/plans/2026-11-29-issue-007-lazy-chromadb-implementation.md) records the verified gaps and frozen base.
**GitHub:** https://github.com/sriharshaguthikonda/easy-local-rag/issues/7
**Labels / priority:** `priority:P1`, `type:bug`
**Dependencies:** The exception covers existing maintained Chroma entry points and depends on #11's verified embedding contract. Full #22/#22B, #2, #25 and migration retain their existing sequence and gates.

## Implementation slices

1. Keep import and idle UI launch free from Chroma database access. Open a selected local database when the user connects or performs an operation that needs it.
2. Make readers open existing stores and selected collections. Provide setup and retry guidance. Use the verified #11 writer boundary for explicit ingestion and collection creation.
3. Keep successful Streamlit resources in the session and clear stale evidence on failed, empty or changed selections. Verify with synthetic fake clients and native temporary stores.

## Affected interfaces, files, and artifacts

- Maintained Chroma reader and writer entry points listed in the implementation plan, plus their behavioral tests.
- Public behavior: importing Streamlit code does not require a preexisting Chroma collection.

## Concrete actions

- Audit callers of `initialize_collection`; do not create clients per rerun.
- Surface onboarding rather than an import traceback when the collection is absent.
- Confirm existing collections still load without unintended recreation.

## Verification

```powershell
python -m pytest tests -q
python -m py_compile streamlit_groq_lama_chromadb_RAG_ETTS.py streamlit_app.py
streamlit run streamlit_app.py
```

## Closure gate, rollback, and commit boundary

- **Maintained-path closure:** import and idle startup make no Chroma call. An absent or empty temporary Chroma store has actionable onboarding. Existing collections load with their identity, rows and metadata intact. Lookups and failed connection attempts leave collections untouched. The issue closes after independent exact-head verification and the maintained GUI merge.
- **Retirement closure (mutually exclusive):** remove an affected entry point from supported docs and launch surfaces, prove importing every maintained entry point makes no eager Chroma call, and link its maintained lazy-initialized replacement.
- **Rollback constraint:** do not reintroduce import-time `get_collection`; retain data and metadata on any creation-path rollback.
- **Commit:** `fix(#7): lazy-init Chroma collection`.

## Verification receipt

The owner-approved [packet](https://github.com/sriharshaguthikonda/easy-local-rag/pull/82) and [separate activation](https://github.com/sriharshaguthikonda/easy-local-rag/pull/83) established the scope after the #22 LM Studio exception released the slot. The maintained GUI base was `05a21269821bae0bf1280d6207361ee882eb9ff5`, the merge of [PR #80](https://github.com/sriharshaguthikonda/easy-local-rag/pull/80).

- The [tests-only RED commit](https://github.com/sriharshaguthikonda/easy-local-rag/commit/7433cd3389ec861085d2a5072407eb8f01b0ee4f) reproduced 21 failures before the product fix. Detached verification of the first fix found a fixture that read the checkout default. The [fixture correction](https://github.com/sriharshaguthikonda/easy-local-rag/commit/c35abde19ff0ec500951f9442a66aacac1b62d27) isolated that test and the detached rerun passed without a default store.
- Reader and writer code review drove pre-rewrite readiness checks, selection checks before publication of failed or cancelled jobs, Qt error handling, per-batch CSV checks and actionable watcher recovery. A watcher retains the original destination through a temporary failure. Switching to a replacement store requires restarting it deliberately. An existing empty Qt collection stays visibly selected so ingestion into that same collection can make it usable.
- Qt and Streamlit launch disconnected. Existing local stores open by physical database identity and collection UUID. Query-bearing provider calls require usable evidence storage and the compatible embedding model. Existing provider model catalogue discovery retains its earlier behavior.
- The Streamlit observer now displays the specific embedding compatibility error even when the backend wraps it for existing callers. The regression verifies cleared sources and zero generation calls.
- A live Windows junction regression reproduced stale selection access after a directory alias changed targets. The shared reader and writer boundary now verifies the configured directory as well as the resolved database identity. The expanded fixture verified the reader, CSV and watcher paths on Chroma 1.0.16 and 1.5.9.
- Independent reader and storage reviews accepted the final changed paths. A detached verifier at the [exact implementation head](https://github.com/sriharshaguthikonda/easy-local-rag/commit/890f9deff237dccb8490b7ab3c52697442b4c59a) repeated `python -m pytest tests -q` with Python TCP and DNS denied and no default store before or after. All 664 tests passed, including the wrapper for 11 native Chroma 1.0.16 cases. All 25 changed Python files compiled, and the diff and GitHub secret checks passed.
- Chroma 1.5.9 passed all 21 cases in `python -m pytest -q tests/test_chroma_lazy_initialization.py tests/chroma_hybrid_native_cases.py`. Successful and failed lookups preserved migration rows, collections, metadata and evidence in both versions. Real offscreen Qt 5.15.11 and Streamlit 1.37.1 AppTest passed on Chroma 1.0.16, including two separate Streamlit sessions and stale-source clearing.
- [PR #84](https://github.com/sriharshaguthikonda/easy-local-rag/pull/84) merged into the maintained GUI branch as `4efa3674c7f4c49d8d58389116b862f28ae8306e`. The merge parents were the frozen GUI base and the verified head. The merge tree `60d5081bf6418266537cdc959388006700c0a2d6` matched the verified head.

Verification used disposable synthetic databases and stubbed provider transports. It covers maintained Chroma paths. Production enrolment, full #22/#22B, full #27, #2, #25 and migration retain their existing gates.

The store lock coordinates maintained readers and append-only writers. Publication checks the selected store's identity and preserves the evidence snapshot captured for the request. An external process can still edit an in-place collection or race Chroma's create-if-missing SQLite open by removing the file during native startup. [Native Chroma SQLite implementation](https://raw.githubusercontent.com/chroma-core/chroma/1.5.9/rust/sqlite/src/db.rs)
