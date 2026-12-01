# Issue #16: Make fresh-clone setup runnable

[Roadmap ledger](README.md)

**Status:** CLOSED — reproducible maintained Chroma setup verified on Windows and Ubuntu.
**Packet:** [Maintained Chroma installation](../superpowers/plans/2026-12-01-issue-016-maintained-install-implementation.md).
**GitHub:** https://github.com/sriharshaguthikonda/easy-local-rag/issues/16
**Labels / priority:** `priority:P1`, `type:dx`
**Dependencies:** #2A source containment permits secret-safe setup. The owner authorized a one-time 16B setup and verification slice for the current maintained Chroma application after #12 closed and directed separate delivery from #90. The PostgreSQL successor still freezes its own entry points and dependencies through #21/#22 and #26C.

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

## Verification receipt

The [reviewed packet](https://github.com/sriharshaguthikonda/easy-local-rag/pull/91) and [separate activation](https://github.com/sriharshaguthikonda/easy-local-rag/pull/92) scoped the work to maintained Chroma. [Implementation PR #94](https://github.com/sriharshaguthikonda/easy-local-rag/pull/94) merged as `2a8749e28f8147be8e0f6266a473b79bd05f64ed` into the maintained branch. Its tree matches independently reviewed head `fb81235a98a16d6dde32c52d71d711915d79749e` on frozen base `00bcf5d85ec6e881e10364f7501bafc4b1d626a0`. The [published setup guide](https://github.com/sriharshaguthikonda/easy-local-rag/blob/2a8749e28f8147be8e0f6266a473b79bd05f64ed/docs/setup.md) is the contributor entry point.

- RED commit `b1d29aa` reproduced six clean-setup failures. The Ubuntu pinned-corpus smoke later reproduced a distinct NLTK path authorization failure. The focused test reproduced the failure before `4d445ab` and passed after it, including on Windows CPython 3.11.9. NLTK loads its fixed tables from the explicitly configured root and releases the temporary registration even when the corpus is incomplete.
- The [reviewed-head CI run](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/46600803657) used fresh, cache-free, wheel-only environments with pinned uv 0.11.25 and CPython 3.11. Base, Streamlit, desktop, ingest, and all extras plus development tools each installed on Windows AMD64 and Ubuntu 24.04 x86_64. Dependency consistency, SQLite FTS5, and module compilation passed. Under external Python network denial, Windows passed 689 tests and Ubuntu passed 687 with two skips for the optional Windows Git Bash/Node runtime. The separate Windows checkout also ran the documented bootstrap without ambient Python packages.
- Disposable Chroma smoke tests verified a UTF-8 CSV and matching SHA-256 provenance, retrieval through both terminals, explicit Qt Connect and Search Only, and the watcher path with synthetic embeddings. A separate Windows watcher run used a fake loopback Ollama HTTP peer. Windows Chromium verified real offline retrieval and the source-path copy control. On Ubuntu, the documented managed-Python bootstrap and Qt on Xvfb/X11 passed.
- The standalone vault built one synthetic HTML entry using the pinned public `punkt_tab` bundle on both platforms with external Python networking disabled. SHA-256 was `e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106`. The watcher needs neither this asset nor Tk.
- On Windows, two isolated Chromium sessions on Streamlit 1.67.0 verified the interactive source chart and four distinct native SAPI WAV clips with manual playback. Audio messages stayed uncached, rejected and offline answers produced no audio, disconnect reaped the native worker, and an unsafe cache override disabled speech. The browser made no requests away from loopback. Ubuntu eSpeak produced a real RIFF/WAVE file. Browser playback on Linux was outside this smoke. A fresh Windows Node 22 install passed all 15 optional LM Studio wire cases using a synthetic loopback peer.
- The independent review cleared the final head. Tracked-artifact hygiene, placeholder-only `.env.example`, and Git ignores for local credentials and generated data were checked. Both the tracked snapshot and the incoming commits passed gitleaks, including the [reviewed-head secret scan](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/46600803660).

The locked setup supports the documented Windows and Ubuntu pairs. Historical email, Milvus, legacy viewer/launchers and wake-word helpers are outside support. Real provider/model deployments and cloud speech were outside synthetic verification. Production enrolment, #2, full #21/#22/#27, #26C and PostgreSQL migration retain their gates.
