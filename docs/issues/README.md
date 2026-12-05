# Canonical issue-plan index

This index is the authoritative issue/plan/status index and roadmap ledger for
the 27 tracked issues:
[#2](https://github.com/sriharshaguthikonda/easy-local-rag/issues/2) and
[#5](https://github.com/sriharshaguthikonda/easy-local-rag/issues/5) through
[#27](https://github.com/sriharshaguthikonda/easy-local-rag/issues/27), plus
[#37](https://github.com/sriharshaguthikonda/easy-local-rag/issues/37),
[#38](https://github.com/sriharshaguthikonda/easy-local-rag/issues/38) and
[#90](https://github.com/sriharshaguthikonda/easy-local-rag/issues/90).
Canonical issue files are acceptance contracts, not implementation evidence.
Authority precedence is: **GitHub issue = live state and human decisions;
canonical plan = scope, invariants, and closure gates; roadmap ledger =
ordering and handoffs; JIT packet = implementation detail and cannot weaken a
canonical plan.** The status column reflects live state checked on 2026-07-27:
#6 is closed through PR #29 at GUI merge `daecce8a27f50da39284f5519d77b835905209f6`;
#9 is closed through PR #33 at merge `619365224f6db3770d3369fd84a295589699e513`;
#14 is closed as a duplicate; #8 and #15 are closed as completed; and PR #36
merged into the GUI branch as `88d0758ce1ffe6d61dd3ed99c0c5558e1bb8f205`
from reviewed code head `3ced61bcb9957907cc568e2e2560edd6f3c53b83`.

## Required execution order

`#37 -> #38 (independent P0 exception) -> verification-only #5/#7/#12 audits -> #2A -> #18 -> #26A -> separately approved #26B -> #2 closure -> #19A -> #19B -> #20A -> .memory #4 handoff -> #20B -> .memory #5 handoff -> #21A -> #22A -> #23 -> #21B -> #22B -> #24 specification -> #27 -> #25 -> GUI/no-GUI handoff -> #26C -> #26D`

#24 is a specification-only issue. It records the future GUI contract and
salvage decisions; it does not authorize GUI implementation. #17 is an epic,
not a packet. #6 is evidence-link closure only, #14 is a closed duplicate, and
neither has a packet. Legacy issues #5-#16 retain their own closure gates but
must not bypass the consolidation sequence.

The [owner approved #11 alone](https://github.com/sriharshaguthikonda/easy-local-rag/issues/11#issuecomment-7191003443) as a one-time
maintained-Chroma exception while #2 remains open. The exception requires the
#11 packet review and separate activation PR merge, limits verification to
synthetic collections, and leaves #2, #19/#20, and migration gated. #11 has
passed independent verification and closed. The [owner separately approved #10](https://github.com/sriharshaguthikonda/easy-local-rag/issues/10#issuecomment-7200914319)
for maintained ChromaDB. The packet and separate activation merged, and #10
closed after independent verification of the maintained GUI implementation.
#2 and the PostgreSQL migration retain their current gates.

The [owner separately approved #5](https://github.com/sriharshaguthikonda/easy-local-rag/issues/5#issuecomment-7213652317)
for the maintained ChromaDB request boundary at the verified #10/#11 GUI tip.
The #5 [locked packet](https://github.com/sriharshaguthikonda/easy-local-rag/pull/64) merged before separate activation.
#5 closed after independent verification and the approved LM Studio smoke.
#2, full #27, complete #22, #25 and migration retain their gates.

The [owner requested #90 on 2026-11-30](https://github.com/sriharshaguthikonda/easy-local-rag/issues/90#issuecomment-7276335403)
as the #10 follow-up, after maintained hybrid search exceeded its 90-second
capture bound on the real 212,592-chunk collection. #90 is a one-time
maintained Chroma exception while #2 remains open. The owner asked to
sequence it ahead of #16; #16 closed through PR #94 before this activation.
It keeps the #11 contract, the #7 reader guards, the per-store lock and every
migration gate, and it follows the same packet and separate activation merges.
#90 closed after independent verification of the maintained implementation.

## JIT packet policy

Only the next unblocked packet may be created, at
`docs/superpowers/plans/YYYY-MM-DD-issue-NNN-<slug>-implementation.md`.
Each packet names one canonical issue/slice and its canonical plan links to it
once created; this ledger tracks its state. The only states are `queued`,
`planning`, `active`, `review`, `blocked-awaiting-user`, and `closed`. At most
one issue may be `active`: an activated issue is the declared sole active
issue, while stable between-issues/after-closure states may have zero.
#38 completed its independent P0 scope. #2 remains open for the GitHub Support disposition under #26B.

Each packet must contain issue/canonical/roadmap links; exact target branch and
frozen base SHA; maintained-path or retirement mode chosen first; current
caller map/files owned; locked interfaces, schemas, I/O, limits, failure, and
rollback behavior; TDD exact commands with expected failure/pass evidence;
commit boundaries, approval stops, and closure evidence. It may contain no
unresolved placeholder, implementer choice, or speculative dependency.

## Current JIT state

| Issue | State | Packet / next gate |
|---|---|---|
| #2 | blocked-awaiting-user | Source containment and recurrence scanning are in place. The owner confirmed rotating the exposed keys. The 41 rewritten public branch heads scan clean, and 24 read-only PR refs still reach affected commits. |
| #9 | closed | Completed through [PR #33](https://github.com/sriharshaguthikonda/easy-local-rag/pull/33), merged as `619365224f6db3770d3369fd84a295589699e513`; [Issue #9](https://github.com/sriharshaguthikonda/easy-local-rag/issues/9) is closed. |
| #15 | closed | Completed through [PR #36](https://github.com/sriharshaguthikonda/easy-local-rag/pull/36), merged into the GUI branch as `88d0758ce1ffe6d61dd3ed99c0c5558e1bb8f205` from reviewed code head `3ced61bcb9957907cc568e2e2560edd6f3c53b83`. |
| #37 | closed | Ledger validator completed through [PR #41](https://github.com/sriharshaguthikonda/easy-local-rag/pull/41). |
| #38 | closed | Streamlit evidence contract completed through [PR #42](https://github.com/sriharshaguthikonda/easy-local-rag/pull/42) on the GUI lineage. |
| #11 | closed | Completed through [PR #58](https://github.com/sriharshaguthikonda/easy-local-rag/pull/58) at GUI merge `0be9ebe688ffd795960b6761422087105d26e63d`. The verified head `6f878bfeff993ff9e78c23595d40943cf53eeaa7` passed 88 focused and 333 full offline tests. See the [closure evidence](https://github.com/sriharshaguthikonda/easy-local-rag/issues/11#issuecomment-7200752206). |
| #10 | closed | Completed through [PR #62](https://github.com/sriharshaguthikonda/easy-local-rag/pull/62) at GUI merge `89514bf502a39776b2261ff1657146f530364765`. The reviewed head `55a915433e44f5cf0be66453d57a4e9670784021` passed 344 full-suite tests. See the [closure evidence](https://github.com/sriharshaguthikonda/easy-local-rag/issues/10#issuecomment-7201734064). |
| #5 | closed | Completed through [PR #66](https://github.com/sriharshaguthikonda/easy-local-rag/pull/66) at GUI merge `656ae2a905cb4a400e66a9101663de546b2d17e0`. The reviewed head `27959f498b95ca1095f8fff4ec93d50c7c0b2e81` passed 395 network-denied tests and the [amended behavioral smoke](https://github.com/sriharshaguthikonda/easy-local-rag/issues/5#issuecomment-7218099584). See the [closure evidence](https://github.com/sriharshaguthikonda/easy-local-rag/issues/5#issuecomment-7218274040). |
| #27 structural (maintained Chroma) | complete | The [owner-approved packet](https://github.com/sriharshaguthikonda/easy-local-rag/pull/70) and [separate activation](https://github.com/sriharshaguthikonda/easy-local-rag/pull/71) preceded [implementation PR #72](https://github.com/sriharshaguthikonda/easy-local-rag/pull/72), merged to the maintained GUI branch as `a8926023f8c4ef56ec632137200e6ff9904ca675`. The [verification receipt](../superpowers/plans/2026-11-27-issue-027-structural-validation-implementation.md#implementation-receipt) records the exact reviewed head, RED commits and offline tests. Full #27 remains open with its canonical dependencies. |
| #13 | closed | The one-time maintained Chroma exception completed through [PR #76](https://github.com/sriharshaguthikonda/easy-local-rag/pull/76) at GUI merge 435e8f1d7f0212549ab566f5b4c402fadad1d564. The independently reviewed head cea1421796f20cf369dc9a5830d52396e9cf747e passed 534 network-denied tests and 11 native synthetic Chroma cases. See the [verification receipt](ISSUE-013-tiktoken-counter.md#verification-receipt). |
| #22 LM Studio (maintained Chroma) | complete | [PR #80](https://github.com/sriharshaguthikonda/easy-local-rag/pull/80) merged to the maintained GUI branch at `05a21269821bae0bf1280d6207361ee882eb9ff5`. See the [verification receipt](ISSUE-022-provider-modes.md#maintained-chroma-lm-studio-verification). |
| #7 | closed | The maintained Chroma exception completed through [PR #84](https://github.com/sriharshaguthikonda/easy-local-rag/pull/84) at GUI merge `4efa3674c7f4c49d8d58389116b862f28ae8306e`. The independently verified head passed 664 isolated regression tests. See the [verification receipt](ISSUE-007-lazy-chromadb-init.md#verification-receipt). |
| #12 | closed | The one-time maintained Streamlit repair completed through [PR #88](https://github.com/sriharshaguthikonda/easy-local-rag/pull/88) at GUI merge `00bcf5d85ec6e881e10364f7501bafc4b1d626a0`. See the [verification receipt](ISSUE-012-streamlit-tts-worker.md#verification-receipt). |
| #16 | closed | [PR #94](https://github.com/sriharshaguthikonda/easy-local-rag/pull/94) merged reproducible maintained Chroma setup at `2a8749e28f8147be8e0f6266a473b79bd05f64ed`. See the [Windows and Ubuntu verification receipt](ISSUE-016-dx-setup-docs.md#verification-receipt). |
| #90 | closed | [PR #98](https://github.com/sriharshaguthikonda/easy-local-rag/pull/98) merged to the maintained branch at `93199e470408c9c3223af1f71229c60fef44d155`. See the [verification receipt](ISSUE-090-persistent-lexical-index.md#verification-receipt). |
| #20 ingestion (maintained Chroma) | complete | [PR #102](https://github.com/sriharshaguthikonda/easy-local-rag/pull/102) merged at `bcf84f110ea779e0dc461be4578d28b0cd0748c7`. See the [verification receipt](../superpowers/plans/2026-12-04-issue-020-chroma-ingestion-implementation.md#implementation-receipt). Historical #20A/#20B remain open. |
| #23 evaluation (maintained Chroma) | complete | [PR #106](https://github.com/sriharshaguthikonda/easy-local-rag/pull/106) merged as `5de07002de3c8d92de7158a50ceaa15f4f56db0e`. See the [measured baseline](https://github.com/sriharshaguthikonda/easy-local-rag/blob/5de07002de3c8d92de7158a50ceaa15f4f56db0e/docs/Research/issue-023/baseline.md) and [verification receipt](../superpowers/plans/2026-12-05-issue-023-chroma-retrieval-evaluation-implementation.md#implementation-receipt). The historical PostgreSQL parity gate remains open. |
| #21 evidence service and MCP (maintained Chroma) | complete | [PR #110](https://github.com/sriharshaguthikonda/easy-local-rag/pull/110) merged as `1ab2c9023f5c22c681b101bc03e98a5e8e5d91a4`. See the [verification receipt](../superpowers/plans/2026-12-05-issue-021-chroma-mcp-implementation.md#implementation-receipt). Historical #21A/#21B remain open. |
| Active issue | none | The maintained Chroma evidence service and MCP released the implementation slot. |

Workers use this lifecycle exactly: `planner packet -> ChatGPT review -> GSD checker ->
corrector -> docs merge -> separate activation PR merge -> implementer initial TDD commit -> code-review agent ->
accepted-finding fixer commit(s) -> verifier -> orchestrator PR merge/evidence/close`.
ChatGPT review is advisory and does not require code to exist; code review starts after the
initial code commit. A packet may
describe implementation detail only; it cannot relax a canonical scope,
invariant, closure gate, approval, or rollback constraint.

## Gate ledger and reciprocal handoffs

| Gate producer | Pinned SHA / schema | Required evidence | Consumer | State |
|---|---|---|---|---|
| #2A containment | Produced 2026-11-24 | Owner-reported rotation, clean tracked-tree scan and verified missing-key behavior | #18 | Passed for the maintained branch tips. #2 stays open for #26B. |
| #18 inventory/proposed disposition | Produced 2026-11-25 | Immutable public and local ref manifests, redacted scan, proposed dispositions | #26A/#26B, #19A | The current inventory was handed to #26B. The GitHub issue remains open. |
| #26B separately approved rewrite | Writable history updated and verified 2026-11-25 | All-ref post-rewrite evidence or documented, explicitly accepted immutable-ref residual outcome | #2 closure, #19A | GitHub Support disposition and final verification remain pending. |
| #19A audit / #19B export | Not yet produced | frozen snapshot, manifest, checksums, read-only proof | #20A, #25 | Not passed; docs are not proof. |
| #20A | Not yet produced | deterministic package and identity verification | `.memory` #4 | Not passed; docs are not proof. |
| `.memory` #4 | Not yet produced | reciprocal SHA, schema, package version, compatibility command/result | #20B | Not passed; docs are not proof. |
| #20B | Not yet produced | idempotent import and reconciliation evidence | `.memory` #5 | Not passed; docs are not proof. |
| `.memory` #5 | Not yet produced | reciprocal SHA, schema, package version, compatibility command/result | #21A, #22A, #23 | Not passed; docs are not proof. |
| #21A / #22A | Not yet produced | pinned interface compatibility evidence | #23 | Not passed; docs are not proof. |
| #23 | Not yet produced | parity and citation-resolution report | #21B, #22B, #27 | Not passed; docs are not proof. |
| #21B / #22B | Not yet produced | CLI/service and provider integration evidence | #27 | Not passed; docs are not proof. |
| #27 | Not yet produced | answer/citation/abstention verification | #25 | Not passed; docs are not proof. |
| #25 GUI/no-GUI handoff | Not yet produced | immutable issue reference or dated no-GUI decision hash | #26C/#26D | Not passed; docs are not proof. |

Every cross-repository handoff is reciprocal: producer and consumer comments
must each name the other issue, producer commit SHA, schema/API version,
package version, exact compatibility command and passing result, immutable
evidence location, and consumer acceptance. Use this template:

```text
Producer: issue number; commit: exact 40-hex SHA; schema/API: released version; package: name@version
Evidence: immutable path or URL; command: exact command; result: PASS or FAIL
Consumer: issue number; accepted scope/gates: canonical gate names; rollback: named boundary
```

## Interface ownership

- `.memory` #5 owns retrieval, search, hydration, and evidence IDs.
- #21 owns CLI/service ports, transport, and categorized errors.
- #22 owns provider capabilities, status, requests, streaming, and cancellation.
- #27 owns answer, citation, and abstention validation.

No owner may redefine another owner's contract; consumers adapt to the pinned
producer contract through the reciprocal handoff.

## Secondary-gate rule

One packet may satisfy another issue only when every secondary gate is named
before work, verification runs exactly for each named secondary gate, and a
separate evidence comment is posted for each secondary issue. Independent
approval, rollback, or scope means a separate packet.

## Legacy closure routes

| Issue | Maintained default | Retirement default | Closure route |
|---|---|---|---|
| #5 | One-time maintained ChromaDB request-boundary exception | #25 retires unsafe legacy builders | guarded requests, permission and regression evidence; full #27 stays separate |
| #7 | One-time exception for the maintained Chroma entry points | #25 governs eventual retirement | Verified fresh-path, import, retry and existing-data regressions |
| #8 | #26A early hygiene | #26C final supported-path proof | maintained-entry-point coverage or verified retirement |
| #10 | One-time maintained Chroma exception | verified retirement remains a later route | independent full-corpus, identity and concurrency verification |
| #11 | one-time approved maintained Chroma guard and CSV provenance coverage | verified retirement remains an ordinary route outside this exception | independently verified maintained-path regressions |
| #12 | One-time maintained Streamlit speech exception | #22B retains the future client decision | independent session lifecycle and native browser audio verification |
| #13 | Separate maintained Chroma exception for shared request admission | #22/#27 retain their full gates; #25 governs retirement | Candidate-specific budget and publication regressions |
| #16 | Secret-safe 16A and owner-authorized reproducible maintained Chroma setup | #21/#22 and #26C govern the PostgreSQL successor | independently verified setup and runnable maintained entry-point evidence |
| #90 | One-time maintained Chroma exception for the #10 retrieval performance regression | verified retirement remains with #25 | identical results to the request-scoped oracle, measured P1–P6, and independent verification |

## Tracked issues

| Issue | Priority and type | Status | Canonical plan | Dependencies and sequence | GitHub |
|---|---|---|---|---|---|
| #2 | P0 security | Open — awaiting GitHub Support disposition | [Rotate Groq keys](ISSUE-002-rotate-groq-keys.md) | Containment/rotation unlocks #18; early #26B alone rewrites history; #2 closes on its post-rewrite evidence before #19. | [Issue #2](https://github.com/sriharshaguthikonda/easy-local-rag/issues/2) |
| #5 | P1 security | **Closed — independently verified through PR #66** | [Prompt-injection defense](ISSUE-005-prompt-injection.md) | One-time exception after #10/#11. Full semantic validation remains with #27. | [Issue #5](https://github.com/sriharshaguthikonda/easy-local-rag/issues/5) |
| #6 | P0 bug | **Closed — completed through PR #29 at GUI merge `daecce8a27f50da39284f5519d77b835905209f6`** | [MMR embedding fix](ISSUE-006-mmr-embedding-keyerror.md) | Fix commit `de7465902e00e363993f9ea9eb2190ce940e1bed`; preserve #11's embedding contract. | [Issue #6](https://github.com/sriharshaguthikonda/easy-local-rag/issues/6) |
| #7 | P1 bug | **Closed — independently verified through PR #84** | [Lazy Chroma initialization](ISSUE-007-lazy-chromadb-init.md) | The maintained Chroma exception uses the #11 embedding contract. | [Issue #7](https://github.com/sriharshaguthikonda/easy-local-rag/issues/7) |
| #8 | P1 bug | **Closed — completed** | [Config-driven paths](ISSUE-008-config-driven-paths.md) | Completed independently; #16 retains its documentation scope. | [Issue #8](https://github.com/sriharshaguthikonda/easy-local-rag/issues/8) |
| #9 | P0 security | **Closed — completed through PR #33 at merge `619365224f6db3770d3369fd84a295589699e513`** | [Conversation import validation](ISSUE-009-validate-conversation-import.md) | Independent small closure completed; imported sessions never restore trusted retrieval state. | [Issue #9](https://github.com/sriharshaguthikonda/easy-local-rag/issues/9) |
| #10 | P1 performance | **Closed — independently verified through PR #62** | [Full-corpus BM25](ISSUE-010-full-corpus-bm25.md) | One-time Chroma exception after verified #11. Migration and #2 retain their existing gates. The per-query index cost on a real corpus is tracked as #90. | [Issue #10](https://github.com/sriharshaguthikonda/easy-local-rag/issues/10) |
| #11 | P1 bug | **Closed — independently verified through PR #58** | [Embedding-model contract](ISSUE-011-embedding-model-match.md) | The #11 prerequisite for #10 is satisfied. Migration provenance remains gated under #19/#20. | [Issue #11](https://github.com/sriharshaguthikonda/easy-local-rag/issues/11) |
| #12 | P1 bug | **Closed — independently verified through PR #88** | [Streamlit TTS worker](ISSUE-012-streamlit-tts-worker.md) | One-time maintained Streamlit exception. Full #22/#22B still governs future clients. | [Issue #12](https://github.com/sriharshaguthikonda/easy-local-rag/issues/12) |
| #13 | P1 bug | **Closed — independently verified through PR #76** | [Request admission](ISSUE-013-tiktoken-counter.md) | One-time maintained Chroma exception. The full #22/#27 sequence retains its existing gates. | [Issue #13](https://github.com/sriharshaguthikonda/easy-local-rag/issues/13) |
| #14 | P1 enhancement | **Closed — duplicate/superseded** | [Inline citations](ISSUE-014-inline-citations.md) | Retained as closure evidence; #27 owns citation-resolution validation and abstention. | [Issue #14](https://github.com/sriharshaguthikonda/easy-local-rag/issues/14) |
| #15 | P0 bug | **Closed — completed through PR #36** | [Atomic vault write](ISSUE-015-atomic-vault-write.md) | PR #36 merged into the GUI branch as `88d0758ce1ffe6d61dd3ed99c0c5558e1bb8f205`; #20A later replaces production append behavior with deterministic atomic packages. | [Issue #15](https://github.com/sriharshaguthikonda/easy-local-rag/issues/15) |
| #16 | P1 developer experience | **Closed — independently verified through PR #94** | [Setup and dependency docs](ISSUE-016-dx-setup-docs.md) | Windows and Ubuntu maintained Chroma setup verified. #21/#22 and #26C still govern the successor. | [Issue #16](https://github.com/sriharshaguthikonda/easy-local-rag/issues/16) |
| #17 | P0 enhancement | Open — canonical parent epic | [PostgreSQL consolidation](ISSUE-017-postgres-consolidation.md) | Governs the full required execution order and the #18-#27 closure gates. | [Issue #17](https://github.com/sriharshaguthikonda/easy-local-rag/issues/17) |
| #18 | P0 security | Open — current inventory handed to #26B | [Branch and PR inventory](ISSUE-018-branch-pr-inventory.md) | After #2 containment; before early #26, #19, and any branch/PR deletion; docs-only publication only and no ref changes. | [Issue #18](https://github.com/sriharshaguthikonda/easy-local-rag/issues/18) |
| #19 | P0 todo | Open — first migration implementation | [Chroma audit and export](ISSUE-019-chroma-audit-export.md) | #19A audit then #19B export follow #18's inventory/proposed disposition, #26A, separately approved #26B evidence, and #2 closure. | [Issue #19](https://github.com/sriharshaguthikonda/easy-local-rag/issues/19) |
| #20 | P1 enhancement | Open — split into A and B | [Deterministic ingestion](ISSUE-020-deterministic-ingestion.md) | The maintained Chroma slice is tracked above. Migration #20A follows #19; `.memory` #4 follows #20A; #20B follows `.memory` #4. | [Issue #20](https://github.com/sriharshaguthikonda/easy-local-rag/issues/20) |
| #21 | P1 enhancement | Open — migration service gate | [Thin CLI client](ISSUE-021-thin-cli-service-client.md) | The maintained Chroma slice is tracked above. Migration #21A follows `.memory` #5 and #21B follows #23, before #27. | [Issue #21](https://github.com/sriharshaguthikonda/easy-local-rag/issues/21) |
| #22 | P1 security | Open — provider-policy gate | [Provider modes](ISSUE-022-provider-modes.md) | #22A capabilities/status/requests/streaming/cancellation follows `.memory` #5; #22B integration follows #23, before #27. | [Issue #22](https://github.com/sriharshaguthikonda/easy-local-rag/issues/22) |
| #23 | P0 todo | Open — migration parity gate | [Retrieval parity](ISSUE-023-retrieval-parity.md) | After #21A and #22A; before #21B/#22B. | [Issue #23](https://github.com/sriharshaguthikonda/easy-local-rag/issues/23) |
| #24 | P2 enhancement | Open — specification only | [Thin GUI specification](ISSUE-024-thin-gui-spec.md) | After #21B/#22B and before #27; #25 owns a later GUI/no-GUI handoff after cutover. | [Issue #24](https://github.com/sriharshaguthikonda/easy-local-rag/issues/24) |
| #25 | P0 todo | Open — cutover/retirement gate | [Chroma retirement](ISSUE-025-chroma-retirement.md) | After #27 and all migration/client gates; final state creates the blocked GUI issue or records no-GUI, then unlocks late #26. | [Issue #25](https://github.com/sriharshaguthikonda/easy-local-rag/issues/25) |
| #26 | P1 developer experience | Open — split early/late | [Repository cleanup](ISSUE-026-repo-cleanup.md) | 26A/26B follow #2 containment/#18 and close #2 before #19; 26C/26D consume #25's immutable GUI/no-GUI handoff. | [Issue #26](https://github.com/sriharshaguthikonda/easy-local-rag/issues/26) |
| #27 | P0 security | Open — answer-safety gate | [Grounded answers](ISSUE-027-grounded-answers.md) | Extends #5/#13 and owns structured validation associated with closed duplicate #14; after #24 and #21B/#22B, before #25. | [Issue #27](https://github.com/sriharshaguthikonda/easy-local-rag/issues/27) |
| #37 | P1 developer experience | Closed — completed | [Ledger synchronization](ISSUE-037-ledger-sync.md) | Validator shipped through [PR #41](https://github.com/sriharshaguthikonda/easy-local-rag/pull/41). | [Issue #37](https://github.com/sriharshaguthikonda/easy-local-rag/issues/37) |
| #38 | P0 bug | Closed — completed | [Streamlit evidence contract](ISSUE-038-streamlit-evidence-contract.md) | GUI implementation merged through [PR #42](https://github.com/sriharshaguthikonda/easy-local-rag/pull/42). | [Issue #38](https://github.com/sriharshaguthikonda/easy-local-rag/issues/38) |
| #90 | P0 performance | **Closed — independently verified through PR #98** | [Persistent lexical index](ISSUE-090-persistent-lexical-index.md) | One-time Chroma exception. #16 closed through PR #94 before activation and its maintained head is the implementation base. The #10 per-query index cost is tracked here; #11, #7, the store lock and migration gates stay in force. | [Issue #90](https://github.com/sriharshaguthikonda/easy-local-rag/issues/90) |

## Gate discipline

- No branch, PR, Chroma state, or rollback artifact is deleted by planning work.
- No PostgreSQL cutover or Chroma retirement occurs without the explicit
  approvals and measurable gates in #25.
- No future GUI implementation starts under #24; open a separate issue after
  #25 succeeds.
- Update this index whenever a tracked issue changes live state or its closure
  evidence changes.
