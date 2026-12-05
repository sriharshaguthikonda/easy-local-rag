# Issue #23 maintained Chroma retrieval evaluation

[Issue #23](https://github.com/sriharshaguthikonda/easy-local-rag/issues/23) | [Canonical plan](../../issues/ISSUE-023-retrieval-parity.md) | [Issue ledger](../../issues/README.md) | [Prior art](../../Research/landscape.yaml#issue_023_evaluation)

## Scope and acceptance

The owner authorized the maintained Chroma evaluation on 2026-12-05 after
ingestion PR #102 and slot-release PR #103. The implementation targets
`GUI-BM25-hyb-kkro-tkn-lmt-synms-mon-chngs-streamlit-chromadb-docs` from
`bcf84f110ea779e0dc461be4578d28b0cd0748c7`. Merge this packet to main and
merge a separate activation before implementation. The PostgreSQL parity
contract and its dependencies remain in the canonical issue plan.

Add an opt-in, retrieval-only runner. Build a new disposable Chroma collection
from explicit inputs. Rank with the same guarded Chroma and persistent FTS
lookup used by maintained callers. Keep corpus rows, query text, filters,
collection settings and query embeddings fixed across modes. Report exact-lookup outcomes per query. A source snapshot mismatch aborts
the run with a static diagnostic before publication. Preserve current
application defaults, fallback semantics, locking, recovery, and provider
contracts. No production store access or generation is needed.

## Data and procedures

- Author and freeze a compact synthetic notes corpus and graded chunk qrels
  before observing rankings. Include exact file/path and technical terms,
  paraphrases, acronym or punctuation variants, multi-chunk context,
  near-duplicates, and deliberately tempting answerless queries. Explain
  grades per query. Use grade 2 for direct evidence, 1 for useful partial
  evidence, and 0 for no useful evidence. Use a separate runner integrity test
  with fixed vectors and a disposable store in CI.
- Also run the public BEIR SciFact test data. Keep the full 5,183-document
  corpus and select 48 eligible queries by the first 48 SHA-256 digests of
  UTF-8 query IDs in lexical digest order. Eligibility requires positive test
  qrels. Expose full test evaluation as an option. Record the archive checksum,
  frozen input fingerprints, selection and qrel coverage. The abstract is
  the unit judged. A pre-scoring loopback probe found that some full abstracts
  exceed the installed model's 512-token capacity, including an abstract
  segment of 1,136 characters under the maintained 1,200-character setting.
  Use the maintained semantic splitter with an 800-character evaluation cap,
  100 overlap and trim disabled, on the stripped title, blank line and
  abstract. Use the same resulting chunks in every profile. Keep nonblank
  chunks and the full document
  set. Score each source at its first native chunk rank. Later chunks from
  that source consume rank positions and receive zero additional gain.
  Public results cover scientific evidence retrieval with sparse author
  judgments. The 48-query sample
  supports exploratory comparisons and cannot establish a general winner.
- The fixture and public benchmark remain separate. Custom inputs use the
  same explicit bundle protocol and remain local. Grade complete local pairs
  independently of rank where feasible. For larger collections, pool results
  blind across runs and grade previously unseen candidates before treating a
  metric difference as a release decision.
- Use a local installed Ollama model, with literal loopback, disabled redirects
  and proxy inheritance, and digest verification from tags. Reuse the
  maintained embedding transport and the same unmodified query text across
  modes. Acquire embeddings before measuring retrieval, fail on a provider
  or dimension error, and record model identity and the vector digest. The
  report contains no query text, source paths, document text or embeddings.

## Ranking and reporting

The runner exposes lexical, vector and maintained hybrid ranks with the
configured top K. Report the actual returned chunk positions. On datasets
with source qrels, score first occurrence per source at its native rank
and preserve the rank cost of repeated sources. Fixture context coverage
and source duplication are diagnostics alongside chunk relevance. Report
nDCG@10 using linear graded gain, Precision@10, Recall@10 and reciprocal rank
at 10 (positive grade >= 1), plus Judged@10 using the actual returned list.
Never treat absence of a qrel as an explicit negative in the coverage
calculation. Exclude purposefully answerless cases from positive relevance
macro means and report their returned rows separately. Distinguish structural
source resolution from an end-user citation or generation outcome.

Use the existing `ir_measures` scorer behind an isolated locked evaluation
extra. Score the returned order via strictly decreasing synthetic scores,
independent of native similarity scales. Report per-query raw ranks, values,
profiles, and paired deltas, plus macro means by query group. Sample cold
initialization separately from sequential warm query durations and report p50
and p95 as host-specific measurements. Record runtime versions, model and
dataset identities, retrieval parameters, and a reproducible command.
Future settings and code can be compared on the same held-out input and
protocol. Freeze metrics and slice gates before evaluating a candidate.
A hybrid profile can lose on an individual lane or slice. Adoption requires
a repeatable improvement and an investigation of exact lookup, contextual
evidence, answerless behavior, incomplete labels, and runtime regressions.

## Execution tasks and locked interface

1. **Fixture and RED.** Own `tests/fixtures/retrieval_quality_v1.json` and
   `tests/test_retrieval_evaluation.py`. The UTF-8 bundle has `version: 1`,
   `documents: [{id, source, path, text}]`, and
   `queries: [{id, text, group, grades, rationale, required?}]`. Grades
   map chunk IDs to integers 0–2. Unlisted fixture rows are nonrelevant.
   An empty positive set requires the explicit `answerless` group. The
   optional required list names the positive chunks jointly needed for
   context. Freeze the committed fixture before querying. Reject duplicate
   IDs and dangling qrels. Test graded discount math, true numeric rank,
   short lists, explicitly judged zero vs unjudged, and answerless cases.
   Use sentinel query text, path, content and IDs to check report redaction.
2. **Implement runner.** Own `retrieval_evaluation.py` and `retrieval_eval_data.py`, the evaluation
   extra in `pyproject.toml` and `uv.lock`, and the minimal digest guard
   in `chroma_ingest.py`. Import BEIR `corpus.jsonl`, `queries.jsonl`
   and `qrels/test.tsv` directly. Use compact deterministic JSON for the
   normalized-input digest, and a little-endian float32 vector fingerprint.
   Check a supplied expected input digest before opening the provider.
   Seed an isolated temporary Chroma 1.0.16 collection using explicit
   vectors and `file_name` metadata in a separate native process. Bind
   the maintained application state to that temporary workspace. Verify
   hit chunk ID, original source path and document text against the frozen
   input in memory. Use `chroma_hybrid_retrieval.search_store` for every
   query with the native default 50-candidate window, K=10, additional=0
   and no boosts. Use weights (vector, lexical) of (0, 1), (1, 0), (1, 1)
   and (0.5, 0.2) for lexical, vector, equal hybrid and vector-heavy hybrid.
   The vector-heavy profile isolates the weights used by the maintained
   context wrapper from that wrapper's rewrite, keyword boost and extra
   source selection. The evaluation never instantiates the generation path.
   A deterministic-vector integration test exercises all four profiles,
   with a different leading hit in the lexical and vector runs.
3. **Measure and verify.** Own `docs/retrieval-evaluation.md`, README link,
   and the baseline evidence under `docs/Research/issue-023/`. Record the
   fixture fingerprint before scoring. The BEIR SciFact archive is
   `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip`
   with SHA-256
   `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`.
   Verify it before extraction, then record corpus/query/qrel hashes and
   selected panel identity. Run under the repository's egress guard,
   which permits loopback. Use the following commands with a new output
   path outside git and the installed model digest given below:

   ```text
   uv sync --locked --extra evaluation --group dev
   uv run --no-sync python retrieval_evaluation.py describe INPUT [--format beir] [--query-limit 48]
   uv run --no-sync python retrieval_evaluation.py run INPUT [--format beir] [--query-limit 48] --model mxbai-embed-large --model-digest 468836162de7f81e041c43663fedbbba921dcea9b9fefea135685a39b2d83dd8 --input-sha256 DIGEST --output REPORT.json
   ```

   The digest is a model manifest identifier. A missing/remote model,
   unavailable provider, digest drift or malformed vector aborts with a
   static error and no score report. Allow the fixed literal loopback
   Ollama endpoint only. Run the fixture twice and compare the ordered
   ranking plus per-query metric payload, ignoring timing. Record rank
   instability if present. Complete means both measured baselines,
   repeatable fixture results, no unresolved provenance errors, passing
   redaction/validation/native controls, code review and CI. The baseline
   establishes no product-default change. A future change needs separate
   tuning data and an independently evaluated confirmation set. As a
   starting decision rule, require at least +0.02 paired mean nDCG@10,
   zero lost fixture exact top-1 hits and required-context successes,
   no new provenance failures, and warm p95 at most 1.20 times the
   reference on the same host. Where comparative coverage is incomplete
   and judging new candidate-only hits could reverse the decision, mark the
   result inconclusive and expand the blind pool before adoption.

## Verification and closeout

1. On the activated maintained branch, add pytest regressions for metric
   math, incomplete qrels, missing/duplicate IDs, answerless handling, and
   native mode ranking. Run the focused suite before implementing and record
   the actual RED failure. Commit tests before their implementation.
2. Run `uv run --no-sync python -m pytest tests/test_retrieval_evaluation.py -q`
   and the full suite with `tests/egress_guard` on `PYTHONPATH`. Record
   `uv pip check`, compilation, and `git diff --check`. Exercise actual
   lexical, vector, and hybrid ranks with deterministic vectors in CI.
3. Independently review the code and fixture. Run both benchmark workloads
   with real local embeddings. Rerun rank and metric reproducibility,
   investigate disagreements, and check graded fixture labels and rank
   outputs before drawing conclusions. Record any unverified limits.
4. Merge the independently reviewed exact head after Windows and Ubuntu CI.
   Publish the reproducible commands and measured results on the maintained
   branch. Record the merge receipt and release the slot in the canonical
   ledger on main. Keep the historical parity gate open. Rollback removes
   the runner and its evaluation extra. Benchmark stores are disposable.

## Independent methodology review

An independent public-methodology review called for a frozen test panel,
shared indexed units across modes, separate chunk and source interpretation,
judgment coverage, paired deltas, distinct warm and cold timing, case and
acronym examples, and separate no-answer accounting. The contract above
adopts these findings. A fixed SciFact sample supports exploratory
comparisons. Run the full test panel and use separate tuning data before a
ranking default change.

## Implementation receipt

- Planning and separate activation merged in [PR #104](https://github.com/sriharshaguthikonda/easy-local-rag/pull/104)
  and [PR #105](https://github.com/sriharshaguthikonda/easy-local-rag/pull/105). RED commit
  [`598bfb5`](https://github.com/sriharshaguthikonda/easy-local-rag/commit/598bfb5ee9af639064eeedf3e9ab5befa33fc35f)
  produced nine expected missing-module failures under the egress guard.
  The public panel and 800-character splitter profile were fixed before
  scoring.
- Ornith traced maintained retrieval and drafted fixture scenarios.
  The planning review and GSD check shaped the test panel and reporting
  contract. Independent code review drove corrections to sparse judgment
  coverage, exact top-one accounting, input validation, and static failure
  handling. A supplemental ChatGPT advisory review confirmed the
  exploratory scope and called for rank-preserving scoring and more
  complete judgments before a default change.
- [PR #106](https://github.com/sriharshaguthikonda/easy-local-rag/pull/106) merged the reviewed head `e290a91afa12fd5d563c9650dc1b79e619acc590` as
  `5de07002de3c8d92de7158a50ceaa15f4f56db0e`. [Exact-head CI](https://github.com/sriharshaguthikonda/easy-local-rag/actions/runs/47528087513) passed on Windows
  (750 passed) and Ubuntu (748 passed, 2 optional skips), with external Python networking
  blocked during regressions. Local verification recorded 747 full-suite regressions on the initial runner and 15 focused tests on the final code and
  passed compilation, lockfile, installed dependency and diff checks.
- The two fixture runs agreed on all 92 profile-query rows and their
  vector fingerprint. The 48-query SciFact panel used all 5,183
  abstracts, indexed as 17,252 chunks. The independent scoring check
  reproduced all 192 public profile-query rows. Ornith independently checked the interpretation of the public scores and sparse labels.
- Mean nDCG@10 was 0.911 for vector and 0.824 for equal hybrid on
  the fixture, and 0.708 and 0.668 respectively on SciFact. The public
  judgment coverage ranged from 14.6% to 22.5%. Vector-heavy hybrid
  led known-source recall at 0.813. The [measured baseline](https://github.com/sriharshaguthikonda/easy-local-rag/blob/5de07002de3c8d92de7158a50ceaa15f4f56db0e/docs/Research/issue-023/baseline.md)
  documents the exact-path miss, paraphrase differences, repeated
  sources, stale copies, answerless controls and host timing limits.
  Ranker defaults remain as maintained. This receipt releases the slot
  for the maintained evaluation slice. Historical migration gates
  continue to require their own evidence.
