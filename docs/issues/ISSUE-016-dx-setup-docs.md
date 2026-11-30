# Issue #16: Make fresh-clone setup runnable

[Roadmap ledger](README.md)

**Status:** OPEN — maintained Chroma setup packet in planning.
**Packet:** [Maintained Chroma installation](../superpowers/plans/2026-12-01-issue-016-maintained-install-implementation.md).
**GitHub:** https://github.com/sriharshaguthikonda/easy-local-rag/issues/16
**Labels / priority:** `priority:P1`, `type:dx`
[#90](ISSUE-090-persistent-lexical-index.md) is sequenced first by the owner's request. **Dependencies:** #2A source containment permits secret-safe setup. The owner authorized a one-time 16B setup and verification slice for the current maintained Chroma application after #12 closed. The PostgreSQL successor still freezes its own entry points and dependencies through #21/#22 and #26C. No production enrolment or migration handoff is included.

## Implementation slices

### 16A — early secret-safe contributor setup

1. Add a placeholder-only `.env.example`, keep `.env` ignored, document the issue #2 rotation warning, and add the minimal PowerShell venv/test bootstrap.
2. Verify no credential-shaped value or generated local data is present or staged.

### 16B — maintained dependency and entry-point surface

1. Map the actual maintained Chroma terminals, Streamlit, PyQt, CSV importer, HTML watcher and standalone vault utility in `README.md` and `AGENTS.md`. Classify historical email, viewer, and migration scripts and route applicable workflows to the maintained clients.
2. Declare direct dependencies from actual imports. Commit a cross-platform lock with transitive versions and artifact hashes. Separate optional client and ingestion dependencies from developer tools and verify fresh Windows and Linux CPython 3.11 environments.

## Affected interfaces and verification

See the [packet](../superpowers/plans/2026-12-01-issue-016-maintained-install-implementation.md) for the checkout, dependency, runtime and review commands. The fresh-clone evidence must exercise the documented install and maintained entry points against disposable synthetic inputs. Record which optional systems were exercised and check the supported branch for tracked runtime artifacts. Never publish secrets, local Chroma, vault output, or bytecode.

## Closure gate and rollback

- **16A:** Git ignores local credential files. The checked-in example has placeholders and maps to the documented secret-safe bootstrap. Current history remediation status is linked through #2.
- **16B maintained Chroma:** Fresh locked installs, dependency consistency, the full regression suite, native synthetic ingestion and offline runtime evidence on declared platforms, and accurate configuration and support documentation.
- **Unmaintained entry points:** Mark explicitly unsupported. Name the corresponding maintained path wherever one exists. Legacy surfaces without equivalents remain outside the supported setup.
- Revert setup and dependency changes independently of local state. Keep the #2 security controls and #26 consolidation hygiene sequence.
