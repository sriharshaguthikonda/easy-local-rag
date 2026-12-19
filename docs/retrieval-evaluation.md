# Retrieval relevance evaluation

Use this benchmark to compare the maintained Chroma lexical, vector, and
hybrid rankers on a frozen corpus with relevance judgments. Each run builds
a disposable Chroma store and isolates the application's derived state. The
runner calls `chroma_hybrid_retrieval.search_store` for every measured query.
The runner opens only the disposable store and accepts the query text
directly.

## Run a benchmark

Install the locked evaluation extra in the maintained CPython 3.11 setup.
Start Ollama locally with an already-installed embedding model. The runner
accepts the literal loopback Ollama service on port 11434 and requires the
manifest digest shown in its `/api/tags` response. Use the same model and
digest for comparisons of retrieval settings. The example uses the model
manifest measured for this baseline.

```powershell
uv sync --locked --extra evaluation
$env:PYTHONPATH = Join-Path (Get-Location) 'tests/egress_guard'
$fixture = 'tests/fixtures/retrieval_quality_v1.json'
$inputHash = '4621f5a703be9b7d3490e58a883ca29c52ca2f5e6521635e107033964fe481e0'
uv run --no-sync python retrieval_evaluation.py describe $fixture
$modelDigest = '468836162de7f81e041c43663fedbbba921dcea9b9fefea135685a39b2d83dd8'
$output = Join-Path ([IO.Path]::GetTempPath()) 'retrieval-fixture-v1.json'
uv run --no-sync python retrieval_evaluation.py run $fixture --model mxbai-embed-large --model-digest $modelDigest --input-sha256 $inputHash --output $output
```

Use a new output filename for each run. On Ubuntu use the same `uv`
commands and set `PYTHONPATH="$PWD/tests/egress_guard"`. Keep the digest
and describe output with each run. Check the input digest against the
original study manifest before rerunning a published comparison.

The default is now `--fusion relative`. To reproduce the earlier baseline,
append `--fusion rrf` to the `run` command. Check
`manifest.parameters.fusion` before comparing reports. Keep the input hash,
model digest and vector digest fixed when comparing the two methods.

For SciFact, download the [public BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip)
outside git. Verify SHA-256
`536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`
before extracting. Pass the extracted `scifact` directory as input and
add `--format beir --query-limit 48` to both commands. Omit the limit for
the full positive-qrel test set. The fixed 48-query panel uses the smallest
SHA-256 hashes of eligible UTF-8 query IDs, with ID as the tie-breaker.
Every source remains in the collection. The runner joins title and abstract
with a blank line, then uses the maintained semantic splitter with an
800-character cap, 100-character overlap, and trimming disabled. It indexes
every nonblank chunk. The cap was needed for the measured embedding model's
512-token context. Sources retain the upstream SciFact document judgments.
The claims and judgments are CC BY 4.0 and the source abstracts are ODC-By 1.0.
[Dataset paper](https://aclanthology.org/2020.emnlp-main.609/),
[dataset license](https://github.com/allenai/scifact/blob/master/LICENSE.md).

## Create a local relevance set

The version 1 JSON bundle contains `documents` and `queries`. Each document
has a unique `id`, `source` identifier, `path`, and `text`. Use the same
source and path on chunks from one document. Give revised and copied files
their own identities when they can be retrieved independently.

Each query has a unique `id`, `text`, `group`, a `grades` map from chunk
IDs to integers, and a `rationale`. Use 2 for direct evidence, 1 for partial
evidence, and 0 for no usable evidence. The bundle represents a complete
assessment. Unlisted pairs count as grade 0. For example, if answering
requires two neighboring chunks, put both positive IDs in the optional
`required` list. Use group `answerless` when the full corpus lacks relevant
evidence for the query. Score a sparse collection with the BEIR input
shape, which preserves the distinction between zero and unknown judgments.

Author needs and a grading rubric before looking at the rankings. Judge
the full candidate corpus for a small fixture. For a larger sparse
collection, build a pool from multiple distinct rankers and review it
blind before making a release decision. Keep tuning queries separate from
confirmation queries. Use exact file and path cases, variants, rare words,
paraphrases, contextual questions, competing versions, and answerless
near misses drawn from the actual workload.

Keep private inputs and reports outside git. The report uses ID-sorted
one-based query and chunk ordinals. It omits query text, paths, document
text, source and chunk IDs, and vectors. Digests and rankings still describe
the input. Keep the report local for a private study, and use the original
local bundle to map ordinals back to content.

## Read the report

Each active retrieval lane contributes up to 50 candidates. Each profile
returns at most 10 items, with no extra-source selection or query boost.
Lexical uses SQLite FTS5 BM25, vector uses maintained Chroma native search,
and hybrid combines both lists. Relative fusion scales negated distances
and BM25 scores separately from 0 to 1, then sums the weighted scores.
A single score or a flat list contributes half its weight. Reciprocal rank
fusion sums `weight / (60 + rank)` using one-based ranks.
The equal profile assigns weights 1/1.
Vector-heavy uses 0.5/0.2,
the same vector and lexical weights as the context wrapper. This profile
isolates the rank-fusion weights from wrapper-level rewriting, keyword
boosting, and diversity behavior.

- nDCG uses the judgment grade as gain and discounts by log base 2. Recall,
  precision and reciprocal rank treat grade 1 and higher as relevant.
  Precision divides by the requested cutoff even for short lists.
- The fixture scores chunks. SciFact scores a source at its first returned
  chunk. A repeated source still occupies a native rank without earning
  additional credit or moving later hits forward.
- Judgment coverage shows the fraction of returned ranks with assessments.
  Sparse evaluations score unjudged hits as zero gain and show how much
  evidence is missing. High ranks with no label are candidates for blind
  review. The answerless counters show how often the ranker returned
  candidates on queries judged to have no relevant evidence.
- Source resolution is a check that the returned chunk, text and location
  agree with the input. Context coverage reports whether all explicitly
  required chunks appeared. Exact top-one counts how many exact queries
  retrieved grade-2 evidence at rank one.
- Compare the profile means, per-query changes, exact lookup, context
  coverage and repeated sources. The timing is sequential maintained
  retrieval with frozen query vectors, excluding embedding and store
  creation. Use warm timings on the same host for latency comparisons.
  The median and nearest-rank p95 summarize those times. First lexical
  timing includes derived index initialization and can vary across hosts.

For future changes, freeze the same input and compare its report to a
reference report made with the same parameters. Check the input and vector
fingerprint, model digest, profile parameters and scorer version before
treating two runs as a controlled retrieval comparison. Report any
intentional changes to those controls. Compare paired query rows and inspect
large regressions, particularly on held-out exact lookup and context cases.
A prospective default change needs a separate confirmation workload and
sufficient judgment coverage to adjudicate changed results.

See the [measured baseline and follow-up priorities](Research/issue-023/baseline.md).
