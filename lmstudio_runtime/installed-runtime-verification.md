# Installed LM Studio runtime verification

**Status** The owner approved empirical calibration for the experimental #22 candidate on 29 November 2026. The 60,000-token default and 120,000-token opt-in passed on the resident runtime. The 240,000-token retry retained all three markers and reached the output limit, so it failed the normal-completion requirement. Separate PyQt smoke execution and production enrollment remain gated. [Scope amendment](../docs/superpowers/plans/2026-11-29-issue-022-context-calibration.md)

## Binding and local measurements

- LM Studio Desktop `0.4.28+2`, TypeScript SDK `2.1.0`, Vulkan llama.cpp `2.73.0`. The installed runtime's provenance points to upstream `b12270` at `494d0f47bde61fd45018acab8334cdfd0d8b3ca0`.
- The loaded `ornith-1.5-35b-a3b-magicquant` GGUF reported 262,144 tokens through the SDK. Loaded metadata and config agreed, and the installed command line carried `--ctx-size 262144 --parallel 4 --kv-unified --jinja`. A configuration receipt may echo the request. The application allowance comes from the measured local completions below.
- The multi-turn render probe repeatedly returned 258 UTF-8 bytes, 50 tokens and the marker `<|im_start|>assistant\n<think>\n`. Render SHA-256 `71f05d690bb5d8bd610647ba89e0f968433e6548d7cc09c7429e263d053283f4`. Token ID array SHA-256 `e9d44d878a52f039b7dad2b531976cc3d883ef0a1807c0df4cfb4a3f37891d77`. The local GGUF header reports Qwen35MoE GPT-2 BPE, automatic BOS disabled, no automatic EOS override, BOS ID 248044 and EOS ID 248046. Its embedded Jinja SHA-256 is `e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259`.
- Artifact hashes below were rechecked while the same model remained resident. Each request used the Foreman lease, an already-loaded loopback handle, and the native renderer/tokenizer/raw completion sequence. The wire observer compared the dispatch with the counted string and pinned the handle across all RPCs and the terminal receipt. Only synthetic data was sent. The [machine-readable receipt](context-calibration.json) identifies the measured raw bridge and the reviewed product source, probe, lease and SDK lock. Independent review confirmed the product bridge retains the measured instance-bound render, tokenize and raw dispatch sequence.

| Installed artifact | SHA-256 |
| --- | --- |
| App bundle `resources/app/.webpack/main/index.js` | `a462102779fde66d1f03cc2883cacdae29a4367564050d7048b49777f878daae` |
| `llama-server.exe` | `5e8091c5a7f9d24e59c59b3440a8d0563ad1ebbbde6299f144ca579d49022f68` |
| `llama-server-impl.dll` | `9543c1f5f101e7709926a819f5f29614be06934bf228aa63e3ca6685815af51e` |

| Fixture | Counted / reported prompt | Requested / observed output | Stop and marker retention | Prediction time |
| --- | ---: | ---: | --- | ---: |
| Output-limit control | 106 / 106 | 1 / 1 | `maxPredictedTokensReached` | 1 s |
| 256 | 256 / 256 | 1,024 / 285 | EOS, start/middle/end in order | 8 s |
| 60,000 | 60,000 / 60,000 | 1,024 / 162 | EOS, start/middle/end in order | 101 s |
| 120,000 | 120,000 / 120,000 | 1,024 / 164 | EOS, start/middle/end in order | 292 s |
| 240,000, first attempt | 240,000 / unavailable | 1,024 / unavailable | Probe cancelled at deadline during prompt processing. Runner returned idle and the lease released. | 900 s deadline |
| 240,000, seed 101, exact product bridge | 240,000 / 240,000 | 1,024 / 1,024 | `maxPredictedTokensReached`, start/middle/end in order. Admission's terminal check rejects this outcome. | 1,083 s |

## Budget policy

- The native prompt count already includes role delimiters and the assistant generation marker. Measured framing delta was zero. Allow 0–2 additional tokens to cover the pinned BPE path's optional BOS and EOS, and reject a terminal prompt count outside that interval.
- The application defaults to 60,000 total tokens. Reserve the full 1,024-token limit for structured generation and two framing tokens, leaving 58,974 native input tokens. A 120,000 opt-in leaves 118,974. The successful boundary fixtures used the entire selected total as prompt tokens before generating further output, so the admitted worst-case sum sits below the measured occupied sequence length.
- Set `calibrated_context` to 120,000 for this reviewed runtime binding. Leave `context_ceiling` unset for the 60,000 default or set an opt-in up to the calibrated bound. Use the JSON receipt digest as `no_truncation_evidence_sha256` and the framing analysis digest as `evidence_sha256`. Put the reported 262,144 loaded context in `context_tokens` for live drift detection. An app ceiling does not change the model load.
- The deadlines for 60K and 120K are five and ten minutes respectively. The 120K run took 292 seconds, leaving little margin under the previous fixed 300-second deadline. Cancellation and lease recovery remain active throughout.
- The 240K retry spent about 18 minutes in prediction and exhausted its output allocation. Its prompt usage and marker order support the framing measurement at that length. The application ceiling stays at the largest tier that also stopped normally.

## Source rationale and limits

- The pinned SDK sends the exact string to `completeRawText` with an instance specifier. In the installed app bundle `LlamaServerEngineProtocolDriver` calls `/tokenize` with `add_special=false, parse_special=true` and maps raw completion to the local `/v1/completions` without a second render. Relevant decoded character offsets are near 19,763,580, 19,772,556 and 19,955,512. Pinned upstream raw completion uses special-token parsing and enables model-controlled special-token addition. The BPE path bounds that difference to one BOS and one EOS. [LM Studio tokenization](https://lmstudio.ai/docs/typescript/tokenization) · [Pinned SDK raw dispatch](https://github.com/lmstudio-ai/lmstudio-js/blob/0eca19214f508db23c0807598fcba63cb8ba7557/packages/lms-client/src/llm/LLMDynamicHandle.ts#L596-L621) · [Raw tokenization](https://github.com/ggml-org/llama.cpp/blob/494d0f47bde61fd45018acab8334cdfd0d8b3ca0/tools/server/server-context.cpp#L4888-L4896) · [BPE vocabulary](https://raw.githubusercontent.com/ggml-org/llama.cpp/494d0f47bde61fd45018acab8334cdfd0d8b3ca0/src/llama-vocab.cpp)
- Pinned upstream uses unified KV capacity for a single sequence unless an explicit slot or training cap is lower. It rejects overlong raw text and can stop on capacity or output-limit exhaustion. The installed mapper forwards `max_tokens` and echoes the SDK overflow setting; its SDK terminal omits a general truncation flag. Accept missing undocumented flags or config echoes only with the reviewed calibration, stable identity, positive coherent usage and normal completion. Any reported truncation, contradictory field, tool event or incomplete stop still fails closed. [Sequence sizing](https://github.com/ggml-org/llama.cpp/blob/494d0f47bde61fd45018acab8334cdfd0d8b3ca0/src/llama-context.cpp#L385-L403) · [Slot capacity](https://github.com/ggml-org/llama.cpp/blob/494d0f47bde61fd45018acab8334cdfd0d8b3ca0/tools/server/server-context.cpp#L4629-L4638) · [SDK prediction settings](https://lmstudio.ai/docs/typescript/api-reference/llm-prediction-config-input)
- Usage is server-reported. Marker retention samples three positions, and a successful run cannot establish semantic grounding or an engine guarantee for every prompt. The 1 MiB rendered-prompt transport bound can bind before the token ceiling, and clients outside the Foreman lease can contend. Recalibrate after a runtime, model, template, or effective context change. Q-20261128-001 separately exercises the three PyQt publication fixtures.

## Exact-source verification

- Product source `7f0ebfa70d2b10a9d4105a4d7a92057bb84f8013` passed 621 network-denied Python regressions and 11 network-denied native synthetic Chroma cases. The pinned SDK passed nine fake-wire cases, including absent and contradictory completion echoes, cancellation and unexpected tool events. These cases did not open the real Chroma corpus.
- A held-out fixture through that source's Python router and IPC bridge admitted 58,848 tokens including the framing allowance and reserved 1,024. The server reported 58,846 input and 124 output tokens. It completed in 107 seconds with all three markers in order. A separate request was cancelled after arming the prediction lease, returned a typed cancellation, and released the lease. Both identify the same resident through the instance digest in the JSON receipt.
- Bounded Ornith review confirmed that an explicit ceiling cannot exceed the loaded context or the calibrated bound and that an explicit value over 60,000 requires calibration.

## Reproduce locally

Use the candidate's pinned optional dependencies. Run the probe through the existing Foreman slot while resident Ornith is idle. It prints only counts, digests, stop reasons and marker checks. Run each target in a separate invocation.

```powershell
$bash = 'C:/Program Files/Git/bin/bash.exe'
$runtime = (Resolve-Path -LiteralPath './lmstudio_runtime').Path.Replace('\','/')
$node = (Get-Command node.exe).Source.Replace('\','/')
$lms = (Get-Command lms.exe).Source.Replace('\','/')
$env:MSYS2_ARG_CONV_EXCL = '*'
$env:EASY_RAG_PROBE_TARGET = '60000'
& $bash --noprofile --norc "$runtime/lease.sh" 'C:/AI/foreman/Claude/runs/local.slots' $node "$runtime/context_probe.mjs" $lms
```

Use target `1` for the output-limit control. Exit 75 indicates contention. The 240K retry used target `240000` and `EASY_RAG_PROBE_SEED` set to `101`. Keep the same resident model, server, template and context settings.
