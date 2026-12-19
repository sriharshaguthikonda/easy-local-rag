# Optional LM Studio provider for maintained Chroma Qt

**Production is pending.** The current calibration receipt has no recorded live Qt fixture results. The GUI requires a valid local enrolment and passing results for all three fixtures in that receipt. Until then it reports an unavailable provider and preserves retrieved evidence. Search Only remains provider-free. Selecting LM Studio suppresses generation-based query rewriting and Groq model refresh.

## Enrol one deployment for verification

1. Load the reviewed model in LM Studio and wait until it is idle.
2. Install the pinned client libraries with `npm ci --ignore-scripts` from this directory, then run `uv run --no-sync python lmstudio_generation.py --enrol` from the checkout. The command reads the live model identity, runs the 256-token verification prediction under the shared Foreman lease and writes the record to `%LOCALAPPDATA%\easy-local-rag\lmstudio\enrolled.json`.
3. `--status` reports `ready`, `unenrolled`, `stale`, `not_loaded` or `identity_changed`. A `ready` record can run the opt-in smoke below. The normal GUI additionally requires `smoke_passed` to be true. Use `--re-enrol` to replace an existing record after the same checks.

The record holds the model file identity and the digests of the reviewed calibration receipt and runtime analysis, and no instance reference. Each time the app builds the LM Studio router it reads the live loaded model through the probe and binds the current instance. A changed receipt or analysis file makes the enrolment stale. A changed model file or context reports `identity_changed`, and an unloaded model reports `not_loaded`. Both leave no provider available. Enrolment loads no model, writes no LM Studio configuration and grants no API permission.

The optional runtime is Windows Git Bash, Node.js 22 or newer, the installed LM Studio CLI, and the existing Foreman single slot. Install the pinned client libraries with npm ci --ignore-scripts from this directory when preparing a separate verification environment. The runtime uses the existing loopback service on 127.0.0.1:1234 and an instance-specific handle for the already-loaded GGUF. It performs no model load or configuration write. The app uses the standard Foreman slot directory and refuses operation when a slot override is present.

The maintained PyQt worker uses the shared admission and structural publication paths. The bridge refuses unbound identity and context, reserves the full output budget, prohibits alternate providers and keeps the slot while cancelled generation can still be running. A transport failure after dispatch requires runner idle confirmation before lease release. Only one request using the shared slot can run at a time. Clients outside that coordination can still contend, so the bridge checks the runner's idle and queue status before dispatch.

The pinned SDK and fake loopback peer verify the exact render, tokenize and raw dispatch sequence. Local synthetic completions calibrate the installed app build, engine, resident model and active template. The deployment's render-probe digest, instance reference, loaded context and output ceiling must agree at runtime. The [runtime receipt](installed-runtime-verification.md) records the supported totals and the limits of that evidence.

The application default is 60,000 total tokens, limited further by the deployment's calibrated capacity. The reviewed deployment can opt into a higher total with `context_ceiling`, up to its `calibrated_context`. These settings leave the resident configuration alone. Admission reserves the configured output budget in full and includes the tested framing allowance. The deadline is five minutes per 60,000 tokens of admitted capacity and cancellation stays available throughout prefill and generation.

Positive measured prompt and output usage and normal completion are required. A calibrated deployment can accept missing truncation and request echoes. Contradictory echoes, reported truncation and unexpected tool events still fail. Production still requires separate approval and a passing three-fixture smoke on the installed runtime. See the [runtime verification](installed-runtime-verification.md).

## Synthetic verification

With the optional libraries installed, run each case in a fresh process.

    node --conditions=browser bridge.test.mjs normal
    node --conditions=browser bridge.test.mjs tool
    node --conditions=browser bridge.test.mjs truncated
    node --conditions=browser bridge.test.mjs unclosed
    node --conditions=browser bridge.test.mjs cancel
    node --conditions=browser bridge.test.mjs ambiguous
    node --conditions=browser bridge.test.mjs changed
    node --conditions=browser bridge.test.mjs noEcho
    node --conditions=browser bridge.test.mjs echoMismatch
    node --conditions=browser bridge.test.mjs prefilledRaw
    node --conditions=browser bridge.test.mjs prefilledTagged
    node --conditions=browser bridge.test.mjs prefilledMissing
    node --conditions=browser bridge.test.mjs prefilledNested
    node --conditions=browser bridge.test.mjs prefilledMixed
    node --conditions=browser bridge.test.mjs prefilledOverflow

The fake peer uses an ephemeral loopback port and no model. The Python synthetic tests use the real router admission and PyQt worker with fixture inputs and synthetic outputs. The fixture file is shared with the proposed live packet. Its insufficient-evidence case demonstrates that an irrelevant verbatim excerpt can pass span validation and still fail the smoke's relevance criterion. No real collection is needed.

For an approved live run with the reviewed model idle, set `EASY_RAG_LMSTUDIO_LIVE=1` and `EASY_RAG_LMSTUDIO_ENROLMENT` to the enrolment record, then run `uv run --no-sync python -m pytest tests/test_lmstudio_live.py -q -s`. It prints one result per passing fixture without model text. It leaves the receipt and enrolment untouched.

After reviewing a complete passing run, record its three result objects in `liveSmoke.runs` in [context-calibration.json](context-calibration.json). Each needs a unique `fixture` (`answerable`, `insufficient`, `quoted-instruction`) and a boolean `pass` of true. The fixture path and output reserve must match. Changes to the reviewed files invalidate prior enrolments, so re-enrol against the new evidence before use.

See the [locked #22 packet](https://github.com/sriharshaguthikonda/easy-local-rag/pull/78) and [separate activation](https://github.com/sriharshaguthikonda/easy-local-rag/pull/79).
