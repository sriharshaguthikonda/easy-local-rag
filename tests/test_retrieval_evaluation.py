"""Contract tests for the offline retrieval evaluation surface.

The production module deliberately stays import-local in these tests: a missing
or partially implemented evaluator should report each contract failure directly.
"""

import json
from pathlib import Path

import pytest


def _bundle(*, documents=None, queries=None):
    return {
        "version": 1,
        "documents": documents if documents is not None else [
            {
                "id": "doc-a",
                "source": "fixture-source",
                "path": "fixtures/doc-a.txt",
                "text": "apple orchard",
            },
            {
                "id": "doc-b",
                "source": "fixture-source",
                "path": "fixtures/doc-b.txt",
                "text": "berry harbour",
            },
        ],
        "queries": queries if queries is not None else [
            {
                "id": "question-a",
                "text": "apple",
                "group": "answered",
                "grades": {"doc-a": 2, "doc-b": 0},
                "rationale": "known answer",
            }
        ],
    }


def _write_bundle(tmp_path, payload, name="dataset.json"):
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_public_contract_loads_and_describes_a_bundle(tmp_path):
    import retrieval_evaluation as evaluation

    path = _write_bundle(tmp_path, _bundle())
    dataset = evaluation.load_dataset(path)
    description = evaluation.describe(dataset)

    assert isinstance(evaluation.EvaluationError("bad input"), ValueError)
    assert set(description) >= {"input_sha256"}
    assert len(description["input_sha256"]) == 64
    assert int(description["input_sha256"], 16) >= 0


def test_load_dataset_hash_tracks_input_drift(tmp_path):
    import retrieval_evaluation as evaluation

    path = _write_bundle(tmp_path, _bundle())
    first = evaluation.describe(evaluation.load_dataset(path))["input_sha256"]
    changed = _bundle()
    changed["documents"][0]["text"] = "apple orchard revised"
    path.write_text(json.dumps(changed), encoding="utf-8")
    second = evaluation.describe(evaluation.load_dataset(path))["input_sha256"]

    assert second != first


@pytest.mark.parametrize(
    "payload, match",
    [
        (
            _bundle(documents=[
                {"id": "same", "source": "s", "path": "one", "text": "one"},
                {"id": "same", "source": "s", "path": "two", "text": "two"},
            ]),
            "duplicate",
        ),
        (
            _bundle(queries=[{
                "id": "q", "text": "needle", "group": "answered",
                "grades": {"missing-chunk": 3}, "rationale": "bad qrel",
            }]),
            "missing|dangling|unknown",
        ),
    ],
)
def test_load_dataset_rejects_duplicate_and_dangling_document_references(tmp_path, payload, match):
    import retrieval_evaluation as evaluation

    with pytest.raises(evaluation.EvaluationError, match=match):
        evaluation.load_dataset(_write_bundle(tmp_path, payload))


def test_score_ranking_uses_complete_zero_judgments_and_exact_ndcg():
    import retrieval_evaluation as evaluation

    result = evaluation.score_ranking(
        {"ideal": 3, "first": 2, "zero": 0},
        ["first", "ideal", "zero"],
        cutoff=3,
    )

    # The contract uses linear gains: DCG = 2 + 3/log2(3), while ideal is
    # 3 + 2/log2(3).  Grade zero is judged but contributes no gain.
    assert result["ndcg"] == pytest.approx((2 + 3 / 1.584962500721156) / (3 + 2 / 1.584962500721156))
    assert result["rr"] == 1.0
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == 1.0
    assert result["judged"] == 1.0


def test_score_ranking_distinguishes_zero_grade_from_missing_judgment():
    import retrieval_evaluation as evaluation

    result = evaluation.score_ranking({"explicit-zero": 0}, ["explicit-zero", "not-judged"], cutoff=2)

    assert result["judged"] == pytest.approx(1 / 2)
    assert result["ndcg"] is None
    assert result["rr"] is None
    assert result["precision"] is None
    assert result["recall"] is None


def test_score_ranking_uses_cutoff_denominator_and_defines_answerless_coverage():
    import retrieval_evaluation as evaluation

    result = evaluation.score_ranking({}, ["unjudged"], cutoff=4)

    assert result == {
        "ndcg": None,
        "rr": None,
        "precision": None,
        "recall": None,
        "judged": 0.0,
    }


def test_load_dataset_accepts_beir_and_source_repeats_keep_their_slots(tmp_path):
    import retrieval_evaluation as evaluation

    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        json.dumps({"_id": "source-a", "title": "Apple", "text": " orchard"}) + "\n"
        + json.dumps({"_id": "source-b", "title": "Berry", "text": " harbour"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "queries.jsonl").write_text(
        json.dumps({"_id": "q-source", "text": "fruit"}) + "\n", encoding="utf-8"
    )
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq-source\tsource-a\t2\n", encoding="utf-8"
    )

    dataset = evaluation.load_dataset(tmp_path, input_format="beir")
    assert evaluation.describe(dataset)["input_sha256"]
    # A second chunk from one source cannot be silently removed before applying
    # the cutoff: both original retrieved positions consume top-K slots.
    result = evaluation.score_ranking(
        {"source-a": 2, "source-b": 1}, ["source-a", "source-a", "source-b"], cutoff=2
    )
    assert result["precision"] == pytest.approx(1 / 2)
    assert result["recall"] == pytest.approx(1 / 2)


def test_evaluate_native_profiles_are_opaque_sorted_and_answerless(tmp_path):
    import retrieval_evaluation as evaluation

    # These fixed, orthogonal vectors make lexical and vector leaders oppose
    # each other for each query.  No model or network service is involved.
    documents = [
        {
            "id": "docidalpha", "source": "sourcealpha",
            "path": "pathalpha", "text": "apple docalpha",
        },
        {
            "id": "docidbeta", "source": "sourcebeta",
            "path": "pathbeta", "text": "berry docbeta",
        },
    ]
    queries = [
        {
            "id": "queryidalpha", "text": "apple queryalpha",
            "group": "answered", "grades": {"docidbeta": 2},
            "rationale": "Rationale is deliberately private to the report.",
        },
        {
            "id": "queryidbeta", "text": "berry querybeta",
            "group": "answerless", "grades": {}, "rationale": "No answer exists.",
        },
    ]
    vectors = {
        "apple docalpha": [0.0, 1.0],
        "berry docbeta": [1.0, 0.0],
        "apple queryalpha": [1.0, 0.0],
        "berry querybeta": [0.0, 1.0],
    }
    dataset = evaluation.load_dataset(_write_bundle(tmp_path, _bundle(documents=documents, queries=queries)))
    report = evaluation.evaluate(dataset, model="fixed", model_digest="fixed-digest", embed=lambda text: vectors[text])

    assert set(report["profiles"]) >= {"lexical", "vector", "hybrid", "hybrid-vector-heavy"}
    lexical = report["profiles"]["lexical"]["queries"]
    vector = report["profiles"]["vector"]["queries"]
    assert [item["ranking"] for item in lexical] == [[1], [2]]
    assert [item["ranking"] for item in vector] == [[2, 1], [1, 2]]
    for profile in report["profiles"].values():
        rows = profile["queries"]
        assert len(rows) == 2
        assert rows[1]["metrics"] == {
            "ndcg": None, "rr": None, "precision": None, "recall": None, "judged": 1.0,
        }
        assert all(all(isinstance(ordinal, int) and ordinal >= 1 for ordinal in row["ranking"]) for row in rows)

    rendered = json.dumps(report, sort_keys=True)
    for sentinel in (
        "docidalpha", "docidbeta", "sourcealpha", "sourcebeta", "pathalpha", "pathbeta",
        "queryidalpha", "queryidbeta", "docalpha", "docbeta", "queryalpha", "querybeta",
        "Rationale is deliberately private",
    ):
        assert sentinel not in rendered
