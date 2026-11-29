# Issue #7: Lazy-initialize Chroma for fresh installs

[Roadmap ledger](README.md)

**Status:** OPEN. The owner approved a one-time maintained Chroma exception on 29 November 2026 after the LM Studio exception completed. The [implementation plan](../superpowers/plans/2026-11-29-issue-007-lazy-chromadb-implementation.md) records the verified gaps and frozen base. Issue #7 is active in the sole implementation slot under this exception.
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
