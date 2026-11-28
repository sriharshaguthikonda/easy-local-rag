# Installed LM Studio runtime verification

**Status** Render and tokenization verified on the existing resident model. The engine framing and no-truncation guarantee are still open. No deployment evidence digest has been issued and Q-20261128-001 remains gated.

## Observed

- Draft audit base `7fd7782b44afefb8358c88b9cd3d2626c6c709b5`. LM Studio `0.4.28+2`, TypeScript SDK `2.1.0`, and Vulkan llama.cpp `2.73.0`. The runtime's `display-data.json` identifies upstream `b12270`, commit `494d0f47bde61fd45018acab8334cdfd0d8b3ca0`.
- The SDK found one exact local `ornith-1.5-35b-a3b-magicquant` GGUF instance and reported 262,144 tokens in the loaded context. The resident engine command line contained `--ctx-size 262144 --parallel 4 --kv-unified --jinja`. The command line showed neither an explicit per-slot KV cap nor a context-shift flag. These are launch settings. The app uses `/props.default_generation_settings.n_ctx` to actualize loaded context when available and can retain the requested config when the field is absent or invalid.
- The existing leased, render-only check produced 258 UTF-8 bytes and 50 SDK tokens. The marker was `<|im_start|>assistant\n<think>\n`. Render SHA-256 `71f05d690bb5d8bd610647ba89e0f968433e6548d7cc09c7429e263d053283f4`. Token ID array SHA-256 `e9d44d878a52f039b7dad2b531976cc3d883ef0a1807c0df4cfb4a3f37891d77`. The 50 tokens include the rendered role delimiters and the generation marker. No raw completion was sent.
- The GGUF header identifies Qwen35MoE and a GPT-2 BPE tokenizer. It sets `tokenizer.ggml.add_bos_token=false`, omits an automatic EOS override, and gives BOS ID 248044 and EOS ID 248046. The embedded Jinja template SHA-256 is `e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259`. The renderer probe binds the active render for the synthetic messages.

| Installed artifact | SHA-256 |
| --- | --- |
| App bundle `resources/app/.webpack/main/index.js` | `a462102779fde66d1f03cc2883cacdae29a4367564050d7048b49777f878daae` |
| `llama-server.exe` | `5e8091c5a7f9d24e59c59b3440a8d0563ad1ebbbde6299f144ca579d49022f68` |
| `llama-server-impl.dll` | `9543c1f5f101e7709926a819f5f29614be06934bf228aa63e3ca6685815af51e` |

## Derivation and limits

1. In the pinned SDK, `LLM.complete()` sends `completeRawText` with the instance reference, the exact `rawPrompt`, and the prediction configuration. The fake SDK peer verifies this boundary, including marker and Unicode. The installed app bundle's `LlamaServerEngineProtocolDriver` uses `/tokenize` with `add_special=false, parse_special=true`. Its raw completion branch passes the string to `buildTextCompletionRequest` and the local engine `/v1/completions` without a second chat render. The relevant regions start around character offsets 19,763,580, 19,772,556 and 19,955,512 in the decoded app bundle.
2. The linked upstream engine registers `/v1/completions` as raw completion and tokenizes plain text with `add_special=true, parse_special=true`. In the upstream GPT-2 BPE implementation the difference between those two special-token settings is at most one model-controlled BOS and one model-controlled EOS. The inspected GGUF and upstream defaults predict neither addition, so the **conditional** exact delta is 0. The conservative **conditional** range `[0, 2]` allows both additions for all admitted prompts on that path. The source provenance and lease observation do not certify the shipped binary's effective tokenizer flags, prompt conversion, or hidden padding. [Raw route](https://github.com/ggml-org/llama.cpp/blob/494d0f47bde61fd45018acab8334cdfd0d8b3ca0/tools/server/server.cpp#L162-L166) · [Raw tokenization](https://github.com/ggml-org/llama.cpp/blob/494d0f47bde61fd45018acab8334cdfd0d8b3ca0/tools/server/server-context.cpp#L4888-L4896) · [Vocabulary implementation](https://raw.githubusercontent.com/ggml-org/llama.cpp/494d0f47bde61fd45018acab8334cdfd0d8b3ca0/src/llama-vocab.cpp).
3. The upstream engine derives per-sequence context from unified KV or a non-unified division, then caps it by per-slot settings and the model training limit. With only the observed settings, the upstream calculation gives 262,144 tokens for unified KV or 65,536 if divided among four sequences. Both calculations are conditional on the shipped engine and its effective settings. The app's actualization fallback makes the SDK-reported value alone insufficient to verify its provenance for this instance. A **16,384-token application ceiling** would leave margin if the same-instance engine guaranteed at least that much usable single-request capacity, including any internal guard tokens. Use `SDK tokens + verified framing maximum + full reserved output <= 16384`. The conditional +2 would budget this probe as 52 input tokens. The lower ceiling changes only application admission. [KV sequence sizing](https://raw.githubusercontent.com/ggml-org/llama.cpp/494d0f47bde61fd45018acab8334cdfd0d8b3ca0/src/llama-context.cpp) · [Per-slot cap](https://github.com/ggml-org/llama.cpp/blob/494d0f47bde61fd45018acab8334cdfd0d8b3ca0/tools/server/server-context.cpp#L4629-L4638).
4. The installed raw request mapper forwards `max_tokens` but does not forward `contextOverflowPolicy` as an engine option. Its terminal carries the SDK prediction config and maps selected engine stop categories. The mapper consults `truncated` for some limit stops but does not forward a general truncation flag. Thus `stopAtLimit` in the SDK receipt is a consistency check, and EOS alone does not attest that nothing was dropped. The bridge reports truncation status as unknown. The router requires authoritative explicit no-truncation metadata or separately reviewed no-truncation evidence for an explicit lower ceiling. It rejects contradictory metadata in both cases. The upstream default disables context shifting. The installed launch flags and echoed SDK config do not attest the effective setting. The SDK docs describe general overflow policy. [LM Studio configuration reference](https://lmstudio.ai/docs/typescript/api-reference/llm-prediction-config-input) · [Upstream default](https://github.com/ggml-org/llama.cpp/blob/494d0f47bde61fd45018acab8334cdfd0d8b3ca0/common/common.h#L533-L539).

## Reproduce the read-only observation

Use the candidate's pinned optional dependencies and Windows Git Bash. Invoke the probe only through the existing slot helper and while the resident is idle. It makes loaded-instance info, renderer, and tokenizer calls over literal loopback, checks load identity and queue state before reporting, and never sends a completion request. A busy result exits 75 and can be retried.

```powershell
$bash = 'C:/Program Files/Git/bin/bash.exe'
$runtime = (Resolve-Path -LiteralPath './lmstudio_runtime').Path.Replace('\','/')
$node = (Get-Command node.exe).Source.Replace('\','/')
$lms = (Get-Command lms.exe).Source.Replace('\','/')
& $bash "$runtime/lease.sh" 'C:/AI/foreman/Claude/runs/local.slots' $node "$runtime/render_probe.mjs" $lms
```

For source review, compare the installed hashes, inspect the raw/completion and slot code at the pinned upstream revision, and compare the installed app's tokenization, request-mapper and stop-mapper call sites with the derivation above. The SDK docs cover the loaded-handle renderer and tokenizer. [Native tokenization](https://lmstudio.ai/docs/typescript/tokenization) · [SDK raw completion](https://lmstudio.ai/docs/typescript/llm-prediction/completion).

## Question prepared for LM Studio developers

> For LM Studio Desktop 0.4.28+2, llama.cpp Vulkan runtime 2.73.0 and TypeScript SDK 2.1.0, is there a supported way to obtain the actual token IDs or exact token count passed to the engine by a loaded instance’s `complete(rendered)`, the instance’s usable single-request context, and an authoritative truncation or context-shift indicator? We render once with `applyPromptTemplate` and count with `tokenize`. If that receipt is unavailable, can you confirm the engine receives the exact rendered text with only optional BOS/EOS (at most two added tokens), that `maxTokens` is enforced, and that no input is dropped or shifted when the bounded prompt plus the full output reserve fits the verified per-request capacity, including when the SDK echoes `stopAtLimit`?

Keep this question unsent until explicitly authorized. Independently verify the installed guarantee before requesting the separate smoke execution approval.
