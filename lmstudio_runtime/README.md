# Optional LM Studio provider for maintained Chroma Qt

Choose **lmstudio** only when testing an explicitly selected, reviewed local deployment. The normal GUI router has no LM Studio deployment enrolled. It reports an unavailable provider and preserves retrieved evidence. Search Only remains provider-free. Selecting LM Studio suppresses generation-based query rewriting and Groq model refresh.

The optional runtime is Windows Git Bash, Node.js 22 or newer, the installed LM Studio CLI, and the existing Foreman single slot. Install the pinned client libraries with npm ci --ignore-scripts from this directory when preparing a separate verification environment. The runtime uses the existing loopback service on 127.0.0.1:1234 and an instance-specific handle for the already-loaded GGUF. It performs no model load or configuration write. The app uses the standard Foreman slot directory and refuses operation when a slot override is present.

The maintained PyQt worker uses the shared admission and structural publication paths. The bridge refuses unbound identity and context, reserves the full output budget, prohibits alternate providers and keeps the slot while cancelled generation can still be running. A transport failure after dispatch requires runner idle confirmation before lease release. Only one request using the shared slot can run at a time. Clients outside that coordination can still contend, so the bridge checks the runner's idle and queue status before dispatch.

The pinned SDK and fake loopback peer verify the exact render, tokenize and raw dispatch sequence. Local synthetic completions calibrate the installed app build, engine, resident model and active template. The deployment's render-probe digest, instance reference, loaded context and output ceiling must agree at runtime. The [runtime receipt](installed-runtime-verification.md) records the supported totals and the limits of that evidence.

The application default is 60,000 total tokens, limited further by the deployment's calibrated capacity. The reviewed deployment can opt into a higher total with `context_ceiling`, up to its `calibrated_context`. These settings leave the resident configuration alone. Admission reserves the configured output budget in full and includes the tested framing allowance. The deadline is five minutes per 60,000 tokens of admitted capacity and cancellation stays available throughout prefill and generation.

Positive measured prompt and output usage and normal completion are required. A calibrated deployment can accept missing truncation and request echoes. Contradictory echoes, reported truncation and unexpected tool events still fail. Keep production unenrolled pending separate approval and the required smoke.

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

See the [locked #22 packet](https://github.com/sriharshaguthikonda/easy-local-rag/pull/78) and [separate activation](https://github.com/sriharshaguthikonda/easy-local-rag/pull/79).
