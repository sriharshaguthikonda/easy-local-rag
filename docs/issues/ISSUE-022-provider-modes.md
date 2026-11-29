# Issue #22: Explicit provider modes and local/cloud truthfulness

[Roadmap ledger](README.md)

**Status:** Open; follows the thin service boundary.
**GitHub:** [#22](https://github.com/sriharshaguthikonda/easy-local-rag/issues/22)
**Parent epic:** #17.
**Labels / priority:** `priority:P1`, `type:security`.

## Dependencies

Requires #2 secret remediation, #20B's destination integration, and the
service/retrieval contracts from `.memory` #5/#23. Before integration,
reciprocal comments on
[#22](https://github.com/sriharshaguthikonda/easy-local-rag/issues/22),
[#23](https://github.com/sriharshaguthikonda/easy-local-rag/issues/23), and
[`.memory` #5](https://github.com/sriharshaguthikonda/.memory/issues/5) must
record each provider's exact commit SHA, API/schema version, compatibility-test
command and passing result, and package name/version; branch names, `latest`,
placeholders, and mutable references do not pass. Provider-core work may
proceed in parallel with #21 after the shared interface is pinned;
`status`, `doctor`, and `chat` integration additionally requires #21's
reciprocal handoff with the same fields. It runs before #27 grounded-answer
validation and #25 cutover.

## Implementation slices

1. **#22A provider boundary:** own provider capabilities, status, requests, streaming, and cancellation for separate embedding, generation, reranker, STT, and TTS adapters; expose name, endpoint, local/remote classification, model/version, health, timeout/retry, logging, limits, and tokenizer support.
2. **Explicit modes:** `offline-search` has no network/model/speech/telemetry; `local-chat` uses configured local endpoints and fails closed; `cloud-chat` requires selected provider plus disclosure/preview/redaction; `mixed-speech` lists remote speech/TTS and is never described as fully local.
3. **Egress and secrets:** use environment/OS secret store, non-secret sample values only in `.env.example`, startup missing-name checks, redacted diagnostics, all-ref scan/rotation under #2, and per-request egress summary.
4. **Failure behavior:** no implicit fallback between provider classes; distinct retrieval/provider errors; provider loss leaves search-only usable; real provider/tokenizer limits drive budgets/rate controls.

`#22B` is the post-#23 integration slice. It may connect pinned provider
behavior to #21 ports, but cannot redefine `.memory` #5 retrieval/hydration or
#27 answer/citation/abstention validation.

## Maintained Chroma LM Studio packet

The owner approved planning and implementation of a narrow native LM Studio
generation extension for the maintained Chroma PyQt path. The
[implementation packet](../superpowers/plans/2026-11-28-issue-022-lmstudio-maintained-chroma.md)
requires separate activation, tests-only RED, independent exact-head verification
and separate live smoke approval. Full #22A/#22B and their canonical dependencies
retain their gates.

## Maintained Chroma LM Studio verification

[PR #80](https://github.com/sriharshaguthikonda/easy-local-rag/pull/80) merged to
the maintained GUI branch at `05a21269821bae0bf1280d6207361ee882eb9ff5`. The merge
tree matches verified PR head `283797764f081d9aea648d4a0c5aaff51ea761dd`. The
independently reviewed product head was `002c3b52ef24eef982ae1a213c51dc51c185a6fc`.
The final head passed 623 network-denied Python tests, 11 native synthetic Chroma
cases and 15 SDK wire cases. The approved [live smoke receipt](https://github.com/sriharshaguthikonda/easy-local-rag/blob/283797764f081d9aea648d4a0c5aaff51ea761dd/lmstudio_runtime/Q-20261128-001-results.md)
records all three passing synthetic PyQt fixtures. The tested runtime supports a
60,000-token default and a 120,000-token opt-in with full output reservation.
Production enrolment remains disabled. Full #22, full #27, #2 and migration retain
their gates.

## Affected interfaces, files, and artifacts

- Provider adapter interfaces and provider status consumed by #21 `status`/`doctor` and `chat`.
- Mode configuration schema, safe `.env.example`, non-secret resolved config/egress display, and README mode wording.
- Egress record: selected provider, query inclusion, chunk count, source-name redaction state, approximate tokens, and history inclusion.
- Tests: network-free offline mode, no cloud fallback in local mode, approved-cloud-context boundary, redacted secrets, optional dependency absence, limits/tokenizer use, timeout/cancellation.

## Concrete actions

- Require an explicit requested mode and provider selection before generation/speech calls; never infer cloud fallback because a local endpoint failed.
- Keep retrieval independent: every mode can run search-only with no model/speech dependencies.
- Before cloud dispatch, present or safely log the egress record and apply configured source/metadata omission/redaction.
- Redact secret values from exceptions, exports, diagnostics, screenshots, example commands, and prompts. Report missing variable names only.
- Make all mode claims truthful: Groq, Google recognition, Edge TTS, or any remote service makes the relevant path cloud-assisted/mixed.

## Verification

```powershell
python -m pytest tests -q
python -m pytest tests -q -k "provider or offline or egress or secret"
easy-rag status
easy-rag doctor
```

Run an offline-mode network-denial test; simulate a dead local endpoint and assert no cloud call; capture a cloud request through a fake adapter and assert only approved/redacted context is sent; inspect diagnostics for redaction.

## Closure gate

The immutable reciprocal dependency handoffs are recorded; `status`/`doctor`
truthfully identify offline, local, cloud-assisted, or mixed operation; offline
search makes no network calls; local failures never fall back to cloud; cloud
egress is explicit/testable; no secrets appear in tracked files or diagnostic
output; and missing optional providers do not break CLI search.

## Rollback constraints

Mode changes must be reversible configuration changes and must preserve a safe `offline-search` path. Never auto-retry a failed local call through cloud, and never retain sensitive prompt/egress logs by default. #2 controls credential rotation; #25 controls data-platform rollback.

## Commit boundary

Commit provider contracts/mode selection and their fake-adapter tests together; separate commits for each optional provider integration and for README/config documentation.
