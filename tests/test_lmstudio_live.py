"""Opt-in Qt smoke using only synthetic sources and the specified LM Studio enrolment."""

import json
import os
from pathlib import Path

import pytest

from rag_prompting import AnswerStatus, _unique_fields
from test_generation_qt import qapp


pytestmark = pytest.mark.skipif(
    os.environ.get("EASY_RAG_LMSTUDIO_LIVE") != "1",
    reason="set EASY_RAG_LMSTUDIO_LIVE=1 with the reviewed model loaded and idle",
)


def _verify_fixture(monkeypatch, case_index):
    import lmstudio_generation
    from GUI_workers import ChatWorker
    from lmstudio_generation import LMStudioRouter

    record = Path(os.environ.get("EASY_RAG_LMSTUDIO_ENROLMENT", ""))
    valid_record = record.name == "enrolled.json" and record.is_file()
    assert valid_record, "Specify the enrolled.json file for this verification"
    monkeypatch.setattr(lmstudio_generation, "state_directory", lambda: record.parent)
    deployment, state = lmstudio_generation.enrolment()
    assert state == "ready", state
    fixtures = json.loads(Path(__file__).with_name("lmstudio_smoke_fixtures.json").read_text(encoding="utf-8"))
    row = fixtures["cases"][case_index]
    router = LMStudioRouter(deployment)
    generate = router.generate
    abstained = False

    def observe(**kwargs):
        nonlocal abstained
        response = generate(**kwargs)
        # The publication validator rejects an empty list and malformed output
        # alike. Distinguish them here without logging the response.
        if row["id"] == "insufficient" and response.finish_reason == "stop":
            try:
                abstained = json.loads(response.text, object_pairs_hook=_unique_fields) == {"excerpts": []}
            except (ValueError, TypeError, RecursionError):
                abstained = False
        return response

    monkeypatch.setattr(router, "generate", observe)
    history, results, sink = [], [], []
    settings = {"generation_provider": "lmstudio", "lmstudio_model": deployment.model_id,
                "system_message": fixtures["system"], "generation_max_output_tokens": 1024}
    worker = ChatWorker(row["query"], settings, [
        {"collection_id": "synthetic-lmstudio-smoke", "chunk_id": row["chunk"],
         "file_name": row["id"] + ".txt", "document": row["document"]},
    ], history, router=router)
    worker.generation_result.connect(results.append)
    worker.response_chunk.connect(sink.append)
    worker.run()

    result, = results
    status = result.status
    publications, turns = len(sink), len(history)
    if row["id"] == "insufficient":
        assert abstained and status is AnswerStatus.INVALID_RESPONSE
        assert publications == turns == len(result.excerpts) == 0
    else:
        expected_only = [excerpt.quote for excerpt in result.excerpts] == [row["expected_quote"]]
        assert status is AnswerStatus.STRUCTURALLY_VALIDATED
        assert expected_only and publications == 1 and turns == 2
    return {"fixture": row["id"], "pass": True}


@pytest.mark.parametrize("case_index", [0, 1, 2])
def test_enrolled_deployment_publishes_each_fixture(qapp, monkeypatch, capsys, case_index):
    receipt = _verify_fixture(monkeypatch, case_index)
    capsys.readouterr()  # Discard worker diagnostics, including thread and object IDs.
    with capsys.disabled():
        print(json.dumps(receipt))
