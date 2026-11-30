# Issue #12: Stabilize the Streamlit TTS worker

[Roadmap ledger](README.md)

**Status:** CLOSED. The maintained Streamlit repair passed independent verification in [PR #88](https://github.com/sriharshaguthikonda/easy-local-rag/pull/88).
**GitHub:** https://github.com/sriharshaguthikonda/easy-local-rag/issues/12
**Labels / priority:** `priority:P1`, `type:bug`
**Dependencies:** One-time maintained-Chroma exception approved on 30 November 2026. Full #22B governs future clients and retirement. Preserve the disabled-speech fast path.

## Maintained behavior

Fresh opt-in prepares the first 800 characters of the latest accepted Groq answer on the Streamlit host. The owning browser presents a manual play control. Speech defaults to off for every session. Launch from the checkout root to load the included Streamlit configuration. The app disables speech if its audio WebSocket messages could enter the shared cache.

The [maintained Streamlit packet](../superpowers/plans/2026-11-30-issue-012-streamlit-tts-implementation.md) records the historical defects, alternatives, acceptance criteria and frozen base.

## Verification

```powershell
python -m pytest tests/test_streamlit_tts_worker_config.py -q
python -m pytest tests -q
python -m py_compile streamlit_app.py streamlit_tts.py streamlit_groq_lama_chromadb_RAG_ETTS.py
```

## Verification receipt

The [reviewed packet](https://github.com/sriharshaguthikonda/easy-local-rag/pull/86) and [separate activation](https://github.com/sriharshaguthikonda/easy-local-rag/pull/87) limited this repair to maintained Chroma. [PR #88](https://github.com/sriharshaguthikonda/easy-local-rag/pull/88) merged into the maintained branch at `00bcf5d85ec6e881e10364f7501bafc4b1d626a0` with frozen parent `4efa3674c7f4c49d8d58389116b862f28ae8306e` and reviewed head `2d82b28076b48e920a419473506a394ca1cccd68`. The merge tree matches the reviewed checkout.

- RED `3522c00` reproduced the cached worker crossing session boundaries, legacy cloud consent authorizing work after an upgrade, and the missing lifecycle controls. A second RED capacity test showed that a saturated server still attempted to start another native driver. Both were corrected before final verification.
- Each opted-in Streamlit session owns its newest accepted Groq answer, pending speech and latest clip. New turns, selection changes, successful conversation imports and speech disable revoke prior audio. A five-second observer lease and a 15-second synthesis deadline bound cleanup. A nonblocking four-driver limit caps host speech processes without queueing browser work across sessions.
- Windows uses installed Microsoft desktop voices on the Streamlit host. Linux can use an installed eSpeak driver. Speech uses plain UTF-8 on the child's stdin, an allowlisted environment and a private temporary WAV. The worker reaps its child, removes temporary files and rejects malformed or silent output. Terminal and Qt have separate speech policies.
- Chromium against Streamlit 1.37.1 on Windows used two independent browser contexts and a synthetic retrieval/provider fixture. The overlapping sessions played four distinct native PCM clips using explicit playback. The repeated run decoded nine audio WebSocket messages marked uncached, observed zero outbound browser requests, and confirmed no speech for a rejected answer or offline search. Closing one browser during a delayed native synthesis killed and reaped that process, removed its temporary directory and preserved the other session's clip. The same browser verified that an unsafe cache override disables speech while chat still works.
- The exact detached head passed 679 network-denied tests, including native synthetic Chroma and actual child-process cases for deadline, lease expiry and orderly interpreter exit. An independent verifier passed 17 focused speech tests and produced a 3.184-second non-silent 22,050 Hz Windows SAPI clip. The worker completed, stopped and cleared its retained result. Five maintained modules compiled. The independent code reviewer cleared the corrected head. GitHub gitleaks passed.
- Runtime evidence covers Windows. Linux eSpeak and other Streamlit releases remain unverified in this repair. A throttled background tab can let a pending speech lease expire. The maintained Chroma repair used synthetic evidence only. Production enrolment, #2, full #22/#22B, full #27 and the PostgreSQL migration retain their gates.

## Rollback

Disable the local speech toggle to retain text-only chat. A deployment can keep the cache guard and disable the speech option while leaving the text path available.
