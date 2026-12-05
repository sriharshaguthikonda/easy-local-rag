# Maintained Chroma retrieval relevance baseline

Measured on 2026-12-05 with the maintained `search_store` path. Each
active lane used a candidate window of 50. Each profile returned up to
10 chunks. Four profiles shared one disposable Chroma collection per
run, the same input and fixed query vectors, with no rewriting,
boosting, extra-source selection or generation. Equal hybrid used
vector and lexical weights of 1 and 1. Vector-heavy hybrid used 0.5
and 0.2. See the [runner and reproduction commands](../../retrieval-evaluation.md).

## Synthetic notes fixture

35 passages in 34 sources. The fixture was committed before scoring.
Its 23 queries cover lookup, rare terms, paraphrases, spelling and
punctuation, multi-chunk evidence, stale or duplicated sources, and
four answerless controls. The first run measured these ranks.

| Profile | nDCG@10 | MRR@10 | Recall@10 | Precision@10 | Exact top 1 | Required context | Δ nDCG vs equal | W/T/L vs equal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lexical | 0.750 | 0.754 | 0.842 | 0.147 | 2/4 | 3/3 | −0.074 | 1/10/8 |
| Vector | 0.911 | 0.901 | 1.000 | 0.174 | 3/4 | 3/3 | +0.088 | 6/11/2 |
| Equal hybrid | 0.824 | 0.821 | 0.921 | 0.158 | 3/4 | 3/3 | reference | |
| Vector-heavy hybrid | 0.847 | 0.847 | 0.921 | 0.158 | 3/4 | 3/3 | +0.023 | 4/14/1 |

The relevance means and paired counts use the 19 answerable queries.
The fixture judges all returned chunks, with an implicit grade of zero
for omitted pairs. The source check matched every returned chunk to its
frozen text and path. The four answerless queries returned hits in
every profile. Lexical returned 32 chunks across those four queries and
each other profile returned 40. These are near misses with no relevant
evidence.

Both CLI runs rebuilt the collection and obtained local vectors
independently. The input and float32 vector fingerprints, all 92
rankings, query metrics and context outcomes match across the two
runs. An independent implementation recomputed all relevance metrics
from their ordered ranks and the original qrels. [First fixture report](fixture-run1.json)
and [repeat report](fixture-run2.json).

- **Filename-only lookup.** Q2 asks to open `workshop/terms.md`. The
  requested file's chunk contains a definition of kerf and omits its
  path. Lexical missed it entirely. Equal and vector-heavy hybrid placed
  it tenth, and vector placed it ninth. The FTS index searches chunk
  document text, which explains the lack of a direct lexical match
  from the path metadata.
- **Paraphrase.** Vector scored 1.000 across the four paraphrases.
  The other three averaged 0.690. On Q9, the terms “unfinished
  runbook” describe an intent expressed in the relevant text as
  “draft runbooks.” Vector ranked the two relevant passages first and
  second. The other profiles returned neither in the top ten.
- **Version conflicts.** All modes ranked the obsolete Widget spec
  first when Q19 repeated its old color and timeout. All four also
  preferred the superseded copy to the current launch-window note
  on Q17. This warrants explicit version judgment and controlled
  tests of authoritative-source signals.

## BEIR SciFact test panel

5,183 source abstracts became 17,252 chunks. All sources were indexed,
and 48 queries with positive source judgments were selected from the
test split by the frozen SHA-256 rule. Every native rank remained in
the list. A source earned relevance credit at its first rank.

| Profile | nDCG@10 | MRR@10 | Recall@10 | Precision@10 | Judged | Repeated sources | Δ nDCG vs equal | W/T/L vs equal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lexical | 0.602 | 0.573 | 0.698 | 0.071 | 14.6% | 17.1% | −0.066 | 2/35/11 |
| Vector | 0.708 | 0.679 | 0.792 | 0.081 | 22.5% | 35.2% | +0.039 | 9/32/7 |
| Equal hybrid | 0.668 | 0.636 | 0.771 | 0.079 | 20.0% | 29.8% | reference | |
| Vector-heavy hybrid | 0.697 | 0.660 | 0.813 | 0.083 | 22.3% | 32.5% | +0.029 | 8/37/3 |

The vector profile had the highest mean nDCG, while vector-heavy
hybrid found the highest fraction of known relevant sources at ten.
The directions differed by claim. On panel ordinal 9 (SciFact claim
1241) vector put the only labeled source first and equal hybrid missed
it. On ordinal 17 (claim 327) equal hybrid raised the only labeled
source from fourth to first. Vector also devoted over a third of
native slots to repeat sources. Test a source-aware candidate or
reranking policy on scientific and multi-chunk notes before adopting
it. Each grouping rule should preserve required context chunks.

Only 14.6–22.5% of retrieved slots had upstream judgments. Unjudged
results earned zero gain under the fixed scoring rule. Candidate-only
judging could change the comparison. Descriptive paired bootstrap
intervals on this panel were −0.037 to +0.118 for vector and −0.005 to
+0.067 for vector-heavy hybrid against equal hybrid. These are
percentile intervals from 10,000 query-resamples with NumPy
`default_rng(23)`. They describe the observed panel and fixed labels.
All 1,920 returned chunks passed the source check. An independent
scoring pass reproduced the metrics for all 192 profile-query rows.
[SciFact report](scifact-run1.json).

## Runtime and reproducibility

The host was Windows 11 Pro build 26200 on an AMD Ryzen AI Max+ Pro
395, with CPython 3.11.9, Chroma 1.0.16, SQLite 3.45.1 and
`ir_measures` 0.4.3. The measured embedding model was
`mxbai-embed-large` (1,024 dimensions) with the manifest digest below.
The maintained ranker and measurement runner were at
`4def3c519751b73c9b6054f9adc237dc23ab30ab`. Follow the
[operator guide](../../retrieval-evaluation.md) using the frozen
fingerprints. The public run reused 17,297 distinct text embeddings
prepared through the pinned loopback provider once before retrieval.
Both fixture runs used the CLI and a fresh store.

| Input | Bundle run 1 | Bundle run 2 | SciFact |
| --- | ---: | ---: | ---: |
| Cold first lexical call | 2.216 s | 2.326 s | 3.021 s |
| Lexical warm p50 / p95 | 2.287 / 2.513 s | 2.277 / 2.561 s | 2.189 / 2.503 s |
| Vector warm p50 / p95 | 2.257 / 2.548 s | 2.238 / 2.598 s | 2.222 / 2.603 s |
| Equal hybrid warm p50 / p95 | 2.275 / 2.692 s | 2.299 / 2.517 s | 2.269 / 2.507 s |
| Vector-heavy hybrid warm p50 / p95 | 2.248 / 2.553 s | 2.288 / 2.789 s | 2.229 / 2.531 s |

Warm timings include guarded subprocess and retrieval overhead.
Embedding, store creation and scoring are outside the timed call.
Local regression tests and parts of the separate benchmark ran
concurrently. These observations establish elapsed costs for the
reported runs. A controlled latency decision requires a quiet replay.

| Fingerprint | SHA-256 |
| --- | --- |
| Installed model manifest | `468836162de7f81e041c43663fedbbba921dcea9b9fefea135685a39b2d83dd8` |
| Synthetic fixture file | `df5ead1f2fb9ed0fd283aca411742e4ccfbcb3a392e590394be9f2680386ff62` |
| Synthetic normalized input | `4621f5a703be9b7d3490e58a883ca29c52ca2f5e6521635e107033964fe481e0` |
| Synthetic float32 vectors | `982777e23737a2f770c28429964dfb0467087b1ee86beef63aadbfd5a3b489d9` |
| SciFact ZIP | `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165` |
| SciFact upstream corpus JSONL | `dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6` |
| SciFact upstream query JSONL | `8ff84a7c903f722981cd8d595c022660140c51867b27608a6d4910db86080313` |
| SciFact upstream test qrels | `0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c` |
| SciFact normalized input (48 queries) | `0c766c84d9738ae7480b4c30e1f9c0865d32fe62958562448f1a27e777ce9494` |
| SciFact float32 vectors | `1fb82bbea11fba8b8c154dd1403705a3e0487602fae3354ff9fc400cfa758a61` |

## Keep and extend the baseline

This fixture is synthetic and small. Its author-frozen judgments
exercise identifiable failure modes. Use a separate independently
judged confirmation set for a default change. SciFact judgments are
at abstract level and sparse. Validating chunk relevance within a
cited abstract requires its own labels. The 48-query panel supports
screening candidates, and different domains or embedding models can
change profile ordering.

Prioritize a scoped exact-path lane that matches normalized
`file_name` components. Compare it with the current ranks on path-only
queries, similarly named decoys, and metadata missing or inconsistent
with content. Preserve the existing eligibility and provenance checks.
For generic-language paraphrases, test lexical term selection or
query-sensitive fusion with an independently judged holdout. Measure
any reduction in false fusion boosts against rare-token and exact
navigational slices. Version-aware ranking needs authoritative version
metadata and adversarial stale-copy tests. Answerless handling needs
separate retrieval confidence and abstention measurements.

Before proposing a default change, freeze the confirmation workload and
require at least +0.02 paired mean nDCG@10 with zero lost exact top-one
or required-context successes. Resolve candidate-only unjudged hits
with a blind pool if they could reverse the decision. Re-measure
retrieval latency on a quiet host under the same settings, with a warm
p95 at most 1.20 times the reference and no provenance failures.
