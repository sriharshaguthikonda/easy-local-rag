# Easy Local RAG handoff

## Recovery branch review, 19 December 2026

The review started with both local and remote `codex/local-gui-recovery`
at `0f8a58e`. The only commit in `db11c34..0f8a58e` covered the relative
launcher and Chroma timeout reporting. Its subject and body match the diff.
It maps the capture deadline and index build budget to
`chroma_search_timeout`. The outer child-process deadline still reports
`busy`, as its regression test specifies.

The fusion, LM Studio and associated documentation changes arrived as
working-tree edits. They had no published commit messages to compare. Codex reviewed the committed patch
and those edits separately in the active session after the configured
standalone CLI rejected the requested model. The review did not change
CLI configuration or use the production store.

## Findings and disposition

| Severity | Pre-fix location | Evidence and disposition |
| --- | --- | --- |
| Medium | `docs/retrieval-evaluation.md:32`, `hybrid_rank_fusion.py:106` | The prior benchmark command silently changed rankers. `8470d71` records the new default and documents `--fusion rrf` for baseline comparisons. |
| High | `lmstudio_runtime/installed-runtime-verification.md:3` | The current calibration records context probes but no live Qt runs. `f145325` separates those claims and retains the complete prior receipt. |
| Low | `rag_mcp.py:61` | The timeout code lacked an MCP regression. `f45009c` checks the static response through the client, including no query or path echo. |
| High | `GUI_chat.py:130` | The GUI thread ran a potentially blocking metadata probe and cached a stale result. `d3ac869` resolves the instance in each chat worker. |
| High | `GUI_workers.py:113` | The blank default model pin stopped enrolled requests. `8fdab55` uses the single eligible model only for a blank pin and still rejects explicit mismatches. |
| High | `lmstudio_generation.py:273` | A valid `--status` raised `NameError`. `f52834f` places the entry point after the deployment definition. |
| High | `lmstudio_generation.py:203` | Incomplete metadata could match a missing device field. `ac3b426` checks every identity field and type. |
| High | `lmstudio_generation.py:142–168, 229–235` | Enrolment accepted a different instance's control and raised raw key errors on missing fields. `b5a4217` validates the deployment, prepared identity digest, context, target and completion before writing. |
| Medium | `lmstudio_generation.py:237–248` | A fixed temporary filename could overwrite another file. Directory creation could expose local paths in a traceback. `94b3ab7` isolates replacement writes and returns a static error. |
| Medium | `groq_Ollama_RAG_Chat.bat:5` | Pausing hid Python's nonzero exit. `e1cbc8f` returns the captured exit code after the pause. The Windows test now observes 7 instead of 0. |
| Medium | `GUI_chat.py:104,116` | Search Only and chat dropped the collection on a transient timeout. `faa22c6` preserves the selection on that code and still clears a changed store. |
| Low | `retrieval_evaluation.py:355,374` | The CLI lacked an end-to-end check of the fusion option. `aa11b60` verifies every search and the saved manifest for both the default and explicit RRF. |
| High | `generation_models.py:1766`, `lmstudio_runtime/README.md:3` | An enrolled model could appear without recorded Qt passes. `9c2c48d` requires three distinct passing cases in the bound receipt, checks the fixture path and output reserve, and separates enrolment status from smoke evidence. |
| High | `tests/test_lmstudio_live.py:19,30,56–60` | A provider failure counted as abstention. A zero opt-in flag still enabled the test. `2b1eaa3` requires explicit opt-in, the specified record, a normally completed empty array for insufficient evidence, and only the expected quotes for the other cases. |
| Low | `lmstudio_generation.py:77,133,168,184,232` | Deeply nested JSON bypassed the CLI's normal errors. `b1e4c2f` handles the decoder failure at each input boundary. |

## Verification

- The Python suite collected 881 cases. Across separate runs and targeted
  reruns, 878 passed and the three live LM Studio cases stayed skipped.
  The wider rerun passed 653 tests and 88 subtests. The final generation,
  lease and Qt subset passed 206 tests with the three live skips. These
  counts overlap. Native Chroma ran on synthetic stores.
- The first network guard blocked Windows event-loop sockets in seven
  MCP and two Streamlit cases. They passed with the repository's loopback
  guard. One TTS lease timeout passed on rerunning its full module.
- All 15 Node bridge cases passed with the fake loopback peer. Python
  compilation and `uv pip check` passed. A 1,000-case comparison reproduced
  prior RRF results. Each outgoing patch received a privacy review and
  a redacted Gitleaks scan before a normal push.
- Six local Z Code assignments returned through Foreman on Strata Qwen.
  The planner and independent reviewer supplied reports. The Python and
  test specialists supplied four proposals that needed integration changes.
  Codex verified the findings, corrected assumptions about record fields,
  injected Qt routers and response types, ran the checks and handled Git.

## Deployment status

The [current calibration](../../lmstudio_runtime/context-calibration.json)
has an empty `liveSmoke.runs`. The normal GUI therefore offers no LM Studio
model. The [verification procedure](../../lmstudio_runtime/README.md)
uses only synthetic inputs. The review could verify neither a passing
live run on this build nor separate production approval. It left the
account's enrolment uninspected and unchanged. Changed receipt or
analysis bytes invalidate a previous enrolment.

## Declined changes and scope

- A rank change on an exact-match fixture is expected when switching from
  reciprocal rank to per-list min-max scoring. The single-hit contribution
  is half the leg weight. Keep both methods available. Relevance on a
  representative held-out set remains unmeasured.
- The outer process deadline retains `busy` because that guard also covers
  store admission and child startup.
- Declined a second check for a zero context.
  `Deployment.valid()` already requires a calibrated context above the
  positive output reserve. A synthetic zero failed that check.
- An extra duplicate-fixture check would repeat the existing length and
  set comparisons. The duplicate regression already passes.
- A blanket CLI exception handler would hide unrelated defects. The new
  regressions exercise the specific JSON parsing failure.
- The public handoff excludes local paths, session identifiers, health
  records, corpus data and private diagnostics. The existing viewer changes,
  draft proposals and unrelated research files remain outside this review.
- This review does not close the credential-history remediation or the
  broader provider, grounding and migration issues. See the
  [canonical issue ledger](https://github.com/sriharshaguthikonda/easy-local-rag/blob/main/docs/issues/README.md).
