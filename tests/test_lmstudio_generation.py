"""Maintained Qt LM Studio contract, using no model or corpus files."""

import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from generation_models import GenerationError
from rag_prompting import AnswerStatus
from test_generation_qt import qapp


MODEL = "fixture-ornith"
MARKER = "<|assistant|>\n"
SYSTEM = {"role": "system", "content": "Use the evidence."}
QUERY = {"role": "user", "content": "Atlas: π blue.\nWhich color?"}
MESSAGES = [SYSTEM, QUERY]


def render(messages):
    return "<s>\n" + "".join(m["content"] + "\n" for m in messages) + MARKER


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@pytest.fixture
def deployment():
    from lmstudio_generation import Deployment, RENDER_PROBE

    return Deployment(
        model_id=MODEL, model_key="fixture/model", model_path="fixture/model.gguf",
        size_bytes=456, instance_reference="fixture-instance-reference",
        context_tokens=64, output_tokens=16, generation_marker=MARKER,
        render_probe_sha256=digest(render(RENDER_PROBE)),
        framing_min=0, framing_max=2, evidence_sha256="e" * 64,
    )


class Session:
    def __init__(self, deployment):
        self.identity = deployment.identity()
        self.metadata = {**self.identity, "effectiveContext": deployment.context_tokens}
        self.requests = []
        self.used = []
        self.count = 5
        self.render_override = None
        self.render_digest_override = None
        self.terminal = {}
        self.omit_terminal = ()
        self.failure = None
        self.during = None
        self.released = False
        self.busy = False

    @contextmanager
    def open(self, deployment, cancelled):
        if self.busy:
            raise GenerationError("resource_busy")
        self.used.append("open")
        try:
            yield self
        finally:
            self.released = True

    def request(self, command, body, cancelled):
        self.requests.append(command)
        if command == "inspect":
            return self.metadata
        if command == "prepare":
            output = self.render_override or render(body["messages"])
            self.used.append(output)
            return {
                "rendered": output, "promptSha256": self.render_digest_override or digest(output),
                "nativeTokens": self.count, "effectiveContext": self.metadata.get("effectiveContext"),
            }
        assert command == "predict"
        if self.during:
            self.during()
        if self.failure:
            raise self.failure
        assert body["promptSha256"] == digest(self.used[-1])
        receipt = {
            "text": "fixture answer", "stopReason": "eosFound", "truncated": False,
            "promptTokens": self.count + 1, "outputTokens": 2,
            "maxTokens": body["maxTokens"], "overflow": "stopAtLimit",
            "effectiveContext": self.metadata.get("effectiveContext"), "identity": self.identity,
            **self.terminal,
        }
        for key in self.omit_terminal:
            receipt.pop(key)
        return receipt


def generate(deployment, session, **options):
    from lmstudio_generation import LMStudioRouter

    router = LMStudioRouter(deployment, session_factory=session.open)
    return router.generate(**{
        "preferred": MODEL, "messages": MESSAGES, "mode": "local-chat",
        "max_output_tokens": 12, "text_only": True, "answer_buffer_bytes": 128,
        **options,
    })


def test_native_count_and_full_output_are_reserved_at_limit(deployment):
    session = Session(deployment)
    session.count = 50
    result = generate(deployment, session)
    assert result.provider == "lmstudio"
    assert result.finish_reason == "stop"
    assert result.admission.input_count.tokens == 52
    assert result.admission.output_tokens == 12
    assert result.admission.context_tokens == 64
    assert session.requests == ["inspect", "prepare", "predict"]
    assert session.released


def test_admission_drops_whole_history_turn_only(deployment):
    session = Session(deployment)
    original_request = session.request

    def request(command, body, cancelled):
        if command == "prepare":
            session.count = 51 if len(body["messages"]) > 2 else 50
        return original_request(command, body, cancelled)

    session.request = request
    history = [{"role": "user", "content": "prior query"}, {"role": "assistant", "content": "prior answer"}]
    outcome = generate(deployment, session, messages=[SYSTEM, *history, QUERY])
    assert outcome.admission.history_turns_removed == 1
    assert session.used[-1] == render([SYSTEM, QUERY])
    assert session.requests == ["inspect", "prepare", "prepare", "predict"]


def test_lower_operator_context_limit_keeps_loaded_capacity_binding(deployment):
    deployment = replace(deployment, context_ceiling=62)
    session = Session(deployment)
    session.count = 49
    with pytest.raises(GenerationError, match="fit"):
        generate(deployment, session)
    assert "predict" not in session.requests


@pytest.mark.parametrize("context", [None, True, 0, 63, 65])
def test_capacity_must_match_verified_loaded_value(deployment, context):
    session = Session(deployment)
    session.metadata["effectiveContext"] = context
    with pytest.raises(GenerationError):
        generate(deployment, session)
    assert "predict" not in session.requests


@pytest.mark.parametrize("field", ["identifier", "modelKey", "instanceReference", "sizeBytes", "path", "deviceIdentifier"])
def test_loaded_identity_mismatch_is_terminal_before_dispatch(deployment, field):
    session = Session(deployment)
    session.metadata[field] = "different"
    with pytest.raises(GenerationError):
        generate(deployment, session)
    assert "predict" not in session.requests


def test_strict_model_pin_and_cloud_request_fail_without_opening_sdk(deployment):
    session = Session(deployment)
    for options in ({"preferred": None}, {"preferred": "other-model"}, {"provider": "groq"},
                    {"mode": "cloud"}, {"tools": []}, {"preset": "unsafe"}):
        with pytest.raises(GenerationError):
            generate(deployment, session, **options)
    assert not session.used


@pytest.mark.parametrize("change", [
    {"render_override": "<s>\nUse the evidence.\nAtlas: π blue.\nWhich color?\n"},
    {"render_override": "<s>\nAtlas: pi blue.\n" + MARKER},
    {"render_digest_override": "bad"},
    {"count": 51},
])
def test_prompt_integrity_and_reservation_refuse_dispatch(deployment, change):
    session = Session(deployment)
    vars(session).update(change)
    with pytest.raises(GenerationError, match="context|fit"):
        generate(deployment, session)
    assert "predict" not in session.requests


def test_missing_framing_evidence_refuses_before_open(deployment):
    session = Session(deployment)
    with pytest.raises(GenerationError):
        generate(replace(deployment, evidence_sha256=""), session)
    assert not session.used


@pytest.mark.parametrize("omit", [
    ("truncated",),
    ("truncated", "stopReason"),
    ("truncated", "promptTokens", "outputTokens"),
])
def test_echoed_request_settings_cannot_attest_no_truncation(deployment, omit):
    session = Session(deployment)
    session.omit_terminal = omit
    with pytest.raises(GenerationError):
        generate(deployment, session)


@pytest.mark.parametrize("state", [None, 0, "false"])
def test_unknown_or_malformed_truncation_requires_evidence(deployment, state):
    session = Session(deployment)
    session.terminal["truncated"] = state
    with pytest.raises(GenerationError):
        generate(deployment, session)


def test_lower_context_ceiling_alone_cannot_attest_no_truncation(deployment):
    deployment = replace(deployment, context_ceiling=32)
    session = Session(deployment)
    session.terminal["truncated"] = None
    with pytest.raises(GenerationError, match="without truncation"):
        generate(deployment, session)


@pytest.mark.parametrize("omit", [False, True])
def test_verified_lower_capacity_bound_can_cover_unknown_truncation(deployment, omit):
    deployment = replace(deployment, context_ceiling=32, no_truncation_evidence_sha256="b" * 64)
    session = Session(deployment)
    session.terminal["truncated"] = None
    if omit:
        session.omit_terminal = ("truncated",)
    assert generate(deployment, session).finish_reason == "stop"


@pytest.mark.parametrize("contradiction", [
    {"truncated": True}, {"truncated": 0}, {"overflow": "truncateMiddle"},
    {"maxTokens": 11}, {"promptTokens": 0}, {"stopReason": "contextLengthReached"},
])
def test_verified_capacity_bound_does_not_override_contradictory_receipt(deployment, contradiction):
    deployment = replace(deployment, context_ceiling=32, no_truncation_evidence_sha256="b" * 64)
    session = Session(deployment)
    session.terminal = {"truncated": None, **contradiction}
    with pytest.raises(GenerationError):
        generate(deployment, session)


@pytest.mark.parametrize("changes", [
    {"no_truncation_evidence_sha256": "b" * 64},
    {"context_ceiling": 32, "no_truncation_evidence_sha256": "e" * 64},
    {"context_ceiling": 32, "no_truncation_evidence_sha256": "bad"},
    {"context_ceiling": 64, "no_truncation_evidence_sha256": "b" * 64},
])
def test_no_truncation_bound_requires_separate_evidence_and_lower_ceiling(deployment, changes):
    assert not replace(deployment, **changes).valid()


@pytest.mark.parametrize(("supported", "ceiling", "expected"), [
    (55_000, None, 55_000),
    (120_000, None, 60_000),
    (120_000, 120_000, 120_000),
    (240_000, 240_000, 240_000),
])
def test_experimental_context_budget_stays_within_local_calibration(deployment, supported, ceiling, expected):
    from lmstudio_generation import LMStudioRouter

    deployment = replace(
        deployment, context_tokens=262_144, output_tokens=1024, context_ceiling=ceiling,
        calibrated_context=supported, no_truncation_evidence_sha256="b" * 64,
    )
    assert LMStudioRouter(deployment).catalogue()[0].context_tokens == expected
    session = Session(deployment)
    session.count = expected - 1024 - deployment.framing_max
    session.omit_terminal = ("truncated", "effectiveContext", "maxTokens", "overflow")
    result = generate(deployment, session, max_output_tokens=1024)
    assert result.admission.output_tokens == 1024
    assert result.admission.input_count.tokens + result.admission.output_tokens == expected
    session.count += 1
    session.requests.clear()
    with pytest.raises(GenerationError, match="fit"):
        generate(deployment, session, max_output_tokens=1024)
    assert "predict" not in session.requests


def test_default_context_is_60k_without_large_operator_selection(deployment):
    from lmstudio_generation import LMStudioRouter

    deployment = replace(deployment, context_tokens=262_144, output_tokens=1024)
    assert LMStudioRouter(deployment).catalogue()[0].context_tokens == 60_000
    assert not replace(deployment, context_ceiling=120_000).valid()


@pytest.mark.parametrize(("ceiling", "seconds"), [(None, 300), (120_000, 600), (240_000, 1200)])
def test_prediction_deadline_scales_with_calibrated_budget(deployment, ceiling, seconds):
    deployment = replace(
        deployment, context_tokens=262_144, output_tokens=1024, context_ceiling=ceiling,
        calibrated_context=240_000, no_truncation_evidence_sha256="b" * 64,
    )
    assert deployment.prediction_timeout_seconds == seconds


@pytest.mark.parametrize("changes", [
    {"context_ceiling": 120_001},
    {"calibrated_context": 0},
    {"calibrated_context": True},
    {"calibrated_context": 262_144},
    {"no_truncation_evidence_sha256": None},
])
def test_calibrated_context_requires_reviewed_bound_and_rejects_larger_override(deployment, changes):
    deployment = replace(
        deployment, context_tokens=262_144, output_tokens=1024,
        calibrated_context=120_000, no_truncation_evidence_sha256="b" * 64,
    )
    assert not replace(deployment, **changes).valid()


@pytest.mark.parametrize(("field", "value"), [
    ("promptTokens", None), ("outputTokens", None), ("identity", {}),
    ("truncated", True), ("overflow", "rollingWindow"), ("maxTokens", 11),
    ("effectiveContext", 65536), ("stopReason", "maxPredictedTokensReached"),
])
def test_calibrated_runtime_still_rejects_missing_required_or_contradictory_metadata(deployment, field, value):
    deployment = replace(
        deployment, context_tokens=262_144, output_tokens=1024,
        calibrated_context=60_000, no_truncation_evidence_sha256="b" * 64,
    )
    session = Session(deployment)
    session.omit_terminal = tuple(key for key in ("truncated", "maxTokens", "overflow", "effectiveContext") if key != field)
    session.terminal[field] = value
    with pytest.raises(GenerationError):
        generate(deployment, session)
    assert session.requests[-1] == "predict"


@pytest.mark.parametrize("terminal", [
    {"identity": {}}, {"effectiveContext": 63}, {"maxTokens": 11},
    {"overflow": "truncateMiddle"}, {"stopReason": "contextLengthReached"},
    {"stopReason": "maxPredictedTokensReached"}, {"stopReason": "toolCalls"},
    {"stopReason": "failed"}, {"promptTokens": None}, {"promptTokens": 8},
    {"promptTokens": 4}, {"outputTokens": 13}, {"outputTokens": None},
    {"truncated": True}, {"text": "x" * 129},
])
def test_no_output_on_unverified_or_incomplete_terminal_receipt(deployment, terminal):
    session = Session(deployment)
    session.terminal = terminal
    with pytest.raises(GenerationError):
        generate(deployment, session)
    assert session.requests[-1] == "predict"
    assert session.released


def test_cancellation_before_or_during_prediction(deployment):
    cancelled = threading.Event()
    session = Session(deployment)
    cancelled.set()
    with pytest.raises(GenerationError, match="[Cc]ancel"):
        generate(deployment, session, cancelled=cancelled)
    assert not session.requests
    cancelled.clear()
    session.during = cancelled.set
    with pytest.raises(GenerationError, match="[Cc]ancel"):
        generate(deployment, session, cancelled=cancelled)
    assert session.released


@pytest.mark.parametrize("busy", [True, False])
def test_failure_or_slot_contention_uses_one_local_attempt(deployment, busy):
    session = Session(deployment)
    session.busy = busy
    session.failure = RuntimeError("sensitive fixture details")
    with pytest.raises(GenerationError) as error:
        generate(deployment, session)
    assert "sensitive" not in str(error.value)
    assert session.requests.count("predict") == (0 if busy else 1)
    assert session.released is not busy


@pytest.mark.parametrize("answer", ["valid", "enrolled", "mismatch", "translated", "off", "search"])
def test_qt_uses_structural_validator_and_never_falls_back(qapp, request, monkeypatch, answer):
    import generation_models
    from GUI_context import rewrite_input_and_generate_synonyms
    from GUI_workers import ChatWorker

    def cloud_or_other(*args, **kwargs):
        pytest.fail("selected LM Studio route reached another provider")

    monkeypatch.setattr(generation_models, "groq_router", cloud_or_other)
    monkeypatch.setattr(generation_models, "ollama_router", cloud_or_other)
    settings = {"generation_provider": "lmstudio", "lmstudio_model": MODEL,
                "generation_router": SimpleNamespace(generate=cloud_or_other),
                "system_message": SYSTEM["content"],
                "generation_max_output_tokens": 12, "just_search": answer == "search"}
    if answer == "enrolled":
        settings["lmstudio_model"] = ""
    elif answer == "mismatch":
        settings["lmstudio_model"] = "other-model"
    session = None
    if answer in {"valid", "enrolled", "mismatch", "translated"}:
        from lmstudio_generation import LMStudioRouter

        deployment = request.getfixturevalue("deployment")
        session = Session(deployment)
        session.terminal["text"] = json.dumps({"excerpts": [
            {"alias": 1, "quote": "Atlas: π blue." if answer != "translated" else "Atlas: pi blue."}
        ]})
        settings["generation_router_lmstudio"] = LMStudioRouter(deployment, session_factory=session.open)
    assert rewrite_input_and_generate_synonyms(settings, "original") == ("original", {})
    worker = ChatWorker("Color on Atlas?", settings, [
        {"collection_id": "test", "chunk_id": "atlas", "file_name": "fixture.txt",
         "document": "Atlas: π blue."},
    ], [])
    results, sink = [], []
    worker.generation_result.connect(results.append)
    worker.response_chunk.connect(sink.append)
    worker.run()
    if answer == "search":
        assert not results and not sink
        return
    expected = {"valid": AnswerStatus.STRUCTURALLY_VALIDATED,
                "enrolled": AnswerStatus.STRUCTURALLY_VALIDATED,
                "mismatch": AnswerStatus.PROVIDER_FAILED,
                "translated": AnswerStatus.INVALID_RESPONSE,
                "off": AnswerStatus.PROVIDER_FAILED}[answer]
    assert results[0].status == expected, session.requests if session else None
    assert results[0].provider == "lmstudio"
    assert bool(sink) is (answer in {"valid", "enrolled"})
    if answer == "mismatch":
        assert not session.used


@pytest.mark.parametrize("case_index", [0, 1, 2])
def test_smoke_fixtures_define_a_structural_and_relevance_boundary(qapp, deployment, case_index):
    from GUI_workers import ChatWorker
    from lmstudio_generation import LMStudioRouter

    fixtures = json.loads(Path(__file__).with_name("lmstudio_smoke_fixtures.json").read_text(encoding="utf-8"))
    row = fixtures["cases"][case_index]
    quote = row["expected_quote"] or row["document"]
    session = Session(deployment)
    session.terminal["text"] = json.dumps({"excerpts": [{"alias": 1, "quote": quote}]})
    history, results, sink = [], [], []
    settings = {"generation_provider": "lmstudio", "lmstudio_model": MODEL,
                "system_message": fixtures["system"], "generation_max_output_tokens": 12}
    worker = ChatWorker(row["query"], settings, [
        {"collection_id": "synthetic-lmstudio-smoke", "chunk_id": row["chunk"],
         "file_name": row["id"] + ".txt", "document": row["document"]},
    ], history, router=LMStudioRouter(deployment, session_factory=session.open))
    worker.generation_result.connect(results.append)
    worker.response_chunk.connect(sink.append)
    worker.run()
    assert results[0].status is AnswerStatus.STRUCTURALLY_VALIDATED
    assert results[0].evidence.context_sha256
    assert results[0].excerpts[0].quote == quote
    assert len(sink) == 1 and len(history) == 2
    # A verbatim but irrelevant excerpt would fail the later live smoke's
    # relevance criterion. The structural validator accepts its exact span.
    assert (quote == row["expected_quote"]) is (row["id"] != "insufficient")


def test_qt_lmstudio_admits_selection_guidance_without_rewriting_evidence(qapp, deployment):
    from GUI_workers import ChatWorker
    from lmstudio_generation import LMStudioRouter
    from rag_prompting import build_numbered_sources, prepare_structural_answer

    fixture = json.loads(Path(__file__).with_name("lmstudio_smoke_fixtures.json").read_text(encoding="utf-8"))
    row = fixture["cases"][2]
    sources = [{"collection_id": "synthetic-lmstudio-smoke", "chunk_id": row["chunk"],
                "file_name": row["id"] + ".txt", "document": row["document"]}]
    baseline = prepare_structural_answer(fixture["system"], row["query"], build_numbered_sources(sources))
    session = Session(deployment)
    session.terminal["text"] = json.dumps({"excerpts": [{"alias": 1, "quote": row["expected_quote"]}]})
    settings = {"generation_provider": "lmstudio", "lmstudio_model": MODEL,
                "system_message": fixture["system"], "generation_max_output_tokens": 12}
    worker = ChatWorker(row["query"], settings, sources, [],
                        router=LMStudioRouter(deployment, session_factory=session.open))
    results, sink = [], []
    worker.generation_result.connect(results.append)
    worker.response_chunk.connect(sink.append)
    worker.run()

    assert results[0].status is AnswerStatus.STRUCTURALLY_VALIDATED
    assert results[0].evidence == baseline.evidence
    assert results[0].excerpts[0].quote == row["expected_quote"]
    assert len(sink) == 1
    assert session.requests == ["inspect", "prepare", "predict"]
    admitted = session.used[-1]
    baseline_system, baseline_user = baseline.messages()
    suffix = baseline_user["content"] + "\n" + MARKER
    assert admitted.endswith(suffix)
    admitted_system = admitted.removesuffix(suffix)
    assert all(part in admitted_system for part in baseline_system["content"].split("\n\n"))
    assert "self-contained" in admitted_system
    assert "only the requested words" in admitted_system
    assert "surrounding attribution" in admitted_system


def test_qt_lmstudio_empty_excerpts_keep_evidence_without_publication(qapp, deployment):
    from GUI_workers import ChatWorker
    from lmstudio_generation import LMStudioRouter

    session = Session(deployment)
    session.terminal["text"] = '{"excerpts":[]}'
    settings = {"generation_provider": "lmstudio", "lmstudio_model": MODEL,
                "system_message": SYSTEM["content"], "generation_max_output_tokens": 12}
    history, results, sink = [], [], []
    worker = ChatWorker("Which color is recorded?", settings, [
        {"collection_id": "synthetic-lmstudio-smoke", "chunk_id": "inspected",
         "file_name": "inspected.txt", "document": "Fixture Atlas was inspected on Tuesday."},
    ], history, router=LMStudioRouter(deployment, session_factory=session.open))
    worker.generation_result.connect(results.append)
    worker.response_chunk.connect(sink.append)
    worker.run()

    assert not results[0].accepted and results[0].evidence
    assert not sink and not history


RUNTIME = {
    "model": MODEL, "reportedContext": 4096, "calibratedDefault": 1024, "highestPassingTotal": 2048,
    "framingMin": 0, "framingMax": 2, "outputReserve": 16, "renderProbeSha256": digest("probe"),
    "generationMarker": MARKER,
}


@pytest.fixture
def enrolment(tmp_path, monkeypatch):
    """A reviewed calibration on disk, a loaded model and a passing control, all synthetic."""
    import lmstudio_generation as module

    receipt, analysis = tmp_path / "context-calibration.json", tmp_path / "analysis.md"
    receipt.write_text(json.dumps({"runtime": RUNTIME}), encoding="utf-8")
    analysis.write_text("reviewed analysis", encoding="utf-8")
    monkeypatch.setattr(module, "_RECEIPT", receipt)
    monkeypatch.setattr(module, "_ANALYSIS", analysis)
    state = SimpleNamespace(
        identity={"identifier": MODEL, "modelKey": "fixture/model", "path": "fixture/model.gguf",
                  "sizeBytes": 456, "instanceReference": "live-instance", "deviceIdentifier": None,
                  "format": "gguf"},
        context=4096, calls=[], controls=[], fail=None,
    )

    def loaded(model_id):
        state.calls.append(model_id)
        if state.fail is not None:
            raise state.fail
        return dict(state.identity), state.context

    def control(_deployment):
        state.controls.append(True)

    state.loaded_identity = module.loaded_identity
    monkeypatch.setattr(module, "loaded_identity", loaded)
    state.control_prediction = module._control_prediction
    monkeypatch.setattr(module, "_control_prediction", control)
    state.module = module
    state.target = module.state_directory() / "enrolled.json"
    state.receipt = receipt
    return state


@pytest.mark.parametrize("response", ["empty", "failure", "syntax", "duplicate", "length", "wrong_file"])
def test_live_smoke_only_counts_an_explicit_abstention(
    qapp, enrolment, monkeypatch, response,
):
    import test_lmstudio_live as smoke

    enrolment.module.enrol()
    record = enrolment.target
    if response == "wrong_file":
        record = record.with_name("other.json")
        record.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("EASY_RAG_LMSTUDIO_ENROLMENT", str(record))
    calls = []

    def generate(self, **kwargs):
        calls.append(True)
        if response == "failure":
            raise GenerationError("provider_error")
        text = {"syntax": "invalid", "duplicate": '{"excerpts":[1],"excerpts":[]}'}.get(
            response, ' { "excerpts" : [ ] } ',
        )
        return SimpleNamespace(text=text, finish_reason="length" if response == "length" else "stop")

    monkeypatch.setattr(enrolment.module.LMStudioRouter, "generate", generate)
    if response == "empty":
        assert smoke._verify_fixture(monkeypatch, 1) == {"fixture": "insufficient", "pass": True}
    else:
        with pytest.raises(AssertionError):
            smoke._verify_fixture(monkeypatch, 1)
    assert calls == ([] if response == "wrong_file" else [True])


@pytest.mark.parametrize("case_index", [0, 2])
@pytest.mark.parametrize("extra_quote", [False, True])
def test_live_smoke_accepts_only_the_expected_excerpt(
    qapp, enrolment, monkeypatch, case_index, extra_quote,
):
    import test_lmstudio_live as smoke

    enrolment.module.enrol()
    monkeypatch.setenv("EASY_RAG_LMSTUDIO_ENROLMENT", str(enrolment.target))
    fixtures = json.loads(Path(__file__).with_name("lmstudio_smoke_fixtures.json").read_text(encoding="utf-8"))
    row = fixtures["cases"][case_index]
    excerpts = [{"alias": 1, "quote": row["expected_quote"]}]
    if extra_quote:
        excerpts.append({"alias": 1, "quote": "Atlas"})

    def generate(self, **kwargs):
        return SimpleNamespace(text=json.dumps({"excerpts": excerpts}), finish_reason="stop")

    monkeypatch.setattr(enrolment.module.LMStudioRouter, "generate", generate)
    if extra_quote:
        with pytest.raises(AssertionError):
            smoke._verify_fixture(monkeypatch, case_index)
    else:
        assert smoke._verify_fixture(monkeypatch, case_index) == {"fixture": row["id"], "pass": True}


def test_without_an_enrolment_the_router_reports_no_provider(enrolment):
    import generation_models

    assert enrolment.module.enrolment() == (None, "unenrolled")
    assert generation_models.lmstudio_router().catalogue() == []


@pytest.fixture
def enrolled_record(enrolment):
    record = {"schema": 1, **enrolment.module.reviewed_binding(), "model_key": "fixture/model",
              "model_path": "fixture/model.gguf", "size_bytes": 456}
    enrolment.target.parent.mkdir(parents=True)
    enrolment.target.write_text(json.dumps(record), encoding="utf-8")
    return enrolment


@pytest.mark.parametrize("missing", ["modelKey", "path", "sizeBytes", "deviceIdentifier"])
def test_status_rejects_missing_identity_fields(enrolled_record, missing):
    del enrolled_record.identity[missing]
    assert enrolled_record.module.enrolment() == (None, "identity_changed")


@pytest.mark.skipif(os.name != "nt", reason="Windows runtime prerequisites")
def test_status_cli_resolves_a_valid_enrolment(enrolled_record, tmp_path, monkeypatch, capsys):
    module = enrolled_record.module
    script = tmp_path / "lmstudio_generation.py"
    shutil.copyfile(module.__file__, script)
    runtime = tmp_path / "lmstudio_runtime"
    runtime.mkdir()
    shutil.copyfile(module._RECEIPT, runtime / "context-calibration.json")
    shutil.copyfile(module._ANALYSIS, runtime / "installed-runtime-verification.md")

    def metadata(command, **_kwargs):
        assert command[-1] == "--metadata"
        payload = {"identity": enrolled_record.identity, "context": enrolled_record.context}
        return subprocess.CompletedProcess(command, 0, json.dumps(payload))

    is_file, is_dir = Path.is_file, Path.is_dir
    monkeypatch.setattr(Path, "is_file", lambda p: p.name == "bash.exe" or is_file(p))
    monkeypatch.setattr(Path, "is_dir", lambda p: p.name == "local.slots" or is_dir(p))
    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.delenv("LOCAL_SLOTS_DIR", raising=False)
    monkeypatch.setattr(subprocess, "run", metadata)
    monkeypatch.setattr(sys, "argv", [str(script), "--status"])
    with pytest.raises(SystemExit) as status:
        runpy.run_path(str(script), run_name="__main__")
    assert status.value.code == 0
    assert json.loads(capsys.readouterr().out) == {"state": "ready", "smoke_passed": False}


def test_enrol_binds_the_reviewed_calibration_to_the_live_instance(enrolment):
    record = enrolment.module.enrol()

    assert enrolment.controls == [True]
    assert (record["model_id"], record["size_bytes"]) == (MODEL, 456)
    deployment, state = enrolment.module.enrolment()
    assert state == "ready"
    assert deployment.instance_reference == "live-instance"
    assert deployment.calibrated_context == 2048
    assert deployment.no_truncation_evidence_sha256 == hashlib.sha256(enrolment.receipt.read_bytes()).hexdigest()
    profile, = enrolment.module.LMStudioRouter(deployment).catalogue()
    assert (profile.id, profile.context_tokens, profile.output_tokens) == (MODEL, 2048, 16)


@pytest.mark.parametrize("problem", [
    None, "absent", "empty", "failed", "duplicate", "malformed", "wrong_budget", "wrong_fixtures",
])
def test_gui_requires_matching_three_fixture_results(enrolment, problem):
    import generation_models

    runs = [{"fixture": name, "pass": True}
            for name in ("answerable", "insufficient", "quoted-instruction")]
    smoke = {"fixtures": "tests/lmstudio_smoke_fixtures.json", "maxOutputTokens": 16, "runs": runs}
    if problem == "empty":
        runs.clear()
    elif problem == "failed":
        runs[1]["pass"] = False
    elif problem == "duplicate":
        runs[1] = runs[0]
    elif problem == "malformed":
        runs[1]["pass"] = "true"
    elif problem == "wrong_budget":
        smoke["maxOutputTokens"] = 1
    elif problem == "wrong_fixtures":
        smoke["fixtures"] = "other.json"
    if problem != "absent":
        enrolment.receipt.write_text(json.dumps({"runtime": RUNTIME, "liveSmoke": smoke}), encoding="utf-8")
    enrolment.module.enrol()
    assert enrolment.module.enrolment()[1] == "ready"  # Direct fixture verification remains possible.
    models = [profile.id for profile in generation_models.lmstudio_router().catalogue()]
    assert models == ([MODEL] if problem is None else [])


def test_enrolment_is_stale_when_the_reviewed_evidence_changes(enrolment):
    import generation_models

    enrolment.module.enrol()
    enrolment.module._ANALYSIS.write_text("recalibrated analysis", encoding="utf-8")

    assert enrolment.module.enrolment() == (None, "stale")
    assert generation_models.lmstudio_router().catalogue() == []


@pytest.mark.parametrize("change", [
    {"sizeBytes": 457}, {"modelKey": "fixture/other"}, {"format": "pq"}, {"deviceIdentifier": "gpu"},
])
def test_enrolment_refuses_a_changed_model_file(enrolment, change):
    enrolment.module.enrol()
    enrolment.identity.update(change)

    assert enrolment.module.enrolment() == (None, "identity_changed")


def test_enrolment_refuses_a_reloaded_context_or_an_unloaded_model(enrolment):
    enrolment.module.enrol()
    enrolment.context = 8192
    assert enrolment.module.enrolment() == (None, "identity_changed")

    enrolment.context = 4096
    enrolment.fail = GenerationError("model_unavailable")
    assert enrolment.module.enrolment() == (None, "not_loaded")


@pytest.mark.parametrize("problem", ["other_model", "control", "context"])
def test_enrol_requires_the_reviewed_model_and_a_passing_control(enrolment, monkeypatch, problem):
    if problem == "other_model":
        enrolment.identity["identifier"] = "fixture-other"
    elif problem == "control":

        def failing_control(_deployment):
            raise GenerationError("incomplete")

        monkeypatch.setattr(enrolment.module, "_control_prediction", failing_control)
    else:
        enrolment.context = 8192

    with pytest.raises(GenerationError):
        enrolment.module.enrol()
    assert not enrolment.target.exists()


def test_an_existing_enrolment_is_replaced_only_on_request(enrolment):
    first = enrolment.module.enrol()
    enrolment.identity["instanceReference"] = "reloaded-instance"

    with pytest.raises(GenerationError) as refused:
        enrolment.module.enrol()
    assert refused.value.code == "resource_busy"
    assert json.loads(enrolment.target.read_text(encoding="utf-8")) == first

    assert enrolment.module.enrol(replace=True) == first
    deployment, state = enrolment.module.enrolment()
    assert (state, deployment.instance_reference) == ("ready", "reloaded-instance")


def test_reenrol_preserves_unrelated_files_and_prior_record_on_failure(enrolment, monkeypatch):
    first = enrolment.module.enrol()
    sibling = enrolment.target.with_suffix(".tmp")
    sibling.write_text("unrelated", encoding="utf-8")

    def deny_replace(*_args):
        raise PermissionError("sensitive-path")

    monkeypatch.setattr(os, "replace", deny_replace)
    with pytest.raises(GenerationError) as failure:
        enrolment.module.enrol(replace=True)
    assert "sensitive-path" not in str(failure.value)
    assert json.loads(enrolment.target.read_text(encoding="utf-8")) == first
    assert sibling.read_text(encoding="utf-8") == "unrelated"
    assert set(enrolment.target.parent.iterdir()) == {sibling, enrolment.target}


def test_enrol_reports_a_blocked_state_directory_without_its_path(enrolment, monkeypatch, capsys):
    blocked = enrolment.receipt.parent / "blocked-state"
    blocked.touch()
    monkeypatch.setattr(enrolment.module, "state_directory", lambda: blocked)
    assert enrolment.module._main(["--enrol"]) == 1
    output = capsys.readouterr()
    assert not output.err and blocked.name not in output.out
    assert json.loads(output.out)["code"] == "provider_error"


@pytest.mark.parametrize("problem", ["other_instance", "no_preparation", "other_context", "wrong_target", None])
def test_control_receipt_must_match_inspected_instance(enrolment, monkeypatch, tmp_path, problem):
    module = enrolment.module
    identity = dict(enrolment.identity)
    if problem == "other_instance":
        identity["instanceReference"] = "different-instance"
    prepared = {
        "phase": "prepared", "target": 256,
        "loadedContext": 8192 if problem == "other_context" else enrolment.context,
        "instanceSha256": digest(json.dumps(identity, ensure_ascii=False, separators=(",", ":"))),
    }
    completed = {"phase": "complete", "target": 1 if problem == "wrong_target" else 256, "pass": True}
    frames = [completed] if problem == "no_preparation" else [prepared, completed]

    def run(command, env, **_kwargs):
        assert "EASY_RAG_LMSTUDIO_MODEL" not in env
        assert env["EASY_RAG_PROBE_TARGET"] == "256"
        return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, frames)))

    monkeypatch.setattr(module, "_control_prediction", enrolment.control_prediction)
    env = {"EASY_RAG_LMSTUDIO_MODEL": "unexpected-override"}
    monkeypatch.setattr(module, "_runtime_environment", lambda: (tmp_path, tmp_path, tmp_path, env))
    monkeypatch.setattr(module, "_run_runtime", run)
    if problem is None:
        module.enrol()
        assert enrolment.module.enrolment()[1] == "ready"
    else:
        with pytest.raises(GenerationError):
            module.enrol()
        assert not enrolment.target.exists()


@pytest.mark.parametrize("missing", ["modelKey", "path", "sizeBytes", "deviceIdentifier"])
def test_enrol_rejects_incomplete_model_identity(enrolment, missing):
    del enrolment.identity[missing]
    with pytest.raises(GenerationError) as failure:
        enrolment.module.enrol()
    assert failure.value.code == "model_unavailable"
    assert not enrolment.controls and not enrolment.target.exists()


@pytest.mark.parametrize("content", ["{", "[]", '{"schema": 2}', '{"schema": 1, "model_id": ""}'])
def test_a_malformed_enrolment_file_is_unenrolled(enrolment, content):
    enrolment.target.parent.mkdir(parents=True)
    enrolment.target.write_text(content, encoding="utf-8")

    assert enrolment.module.enrolment() == (None, "unenrolled")


@pytest.mark.parametrize("source", ["record", "receipt", "metadata", "control"])
def test_cli_rejects_excessive_json_nesting_without_a_traceback(
    enrolment, tmp_path, monkeypatch, capsys, source,
):
    module = enrolment.module
    nested = "[" * (sys.getrecursionlimit() + 1) + "]" * (sys.getrecursionlimit() + 1)
    if source == "record":
        enrolment.target.parent.mkdir(parents=True)
        enrolment.target.write_text(nested, encoding="utf-8")
        assert module._main(["--status"]) == 0
        assert json.loads(capsys.readouterr().out) == {"state": "unenrolled", "smoke_passed": False}
        return
    if source == "receipt":
        enrolment.receipt.write_text(nested, encoding="utf-8")
        assert not module._smoke_passed(digest(nested), 16)
    else:
        if source == "metadata":
            monkeypatch.setattr(module, "loaded_identity", enrolment.loaded_identity)
        else:
            monkeypatch.setattr(module, "_control_prediction", enrolment.control_prediction)
        monkeypatch.setattr(module, "_runtime_environment", lambda: (tmp_path, tmp_path, tmp_path, {}))
        monkeypatch.setattr(module, "_run_runtime", lambda *a, **kw: SimpleNamespace(stdout=nested, returncode=0))
    assert module._main(["--enrol"]) == 1
    error = json.loads(capsys.readouterr().out)
    assert error["state"] == "failed"
    assert error["code"] == {"receipt": "provider_error", "metadata": "model_unavailable",
                              "control": "incomplete"}[source]
    assert not enrolment.target.exists()


@pytest.mark.parametrize("missing", ["generationMarker", "model"])
def test_a_receipt_without_the_required_runtime_fields_binds_nothing(enrolment, missing):
    runtime = {key: value for key, value in RUNTIME.items() if key != missing}
    enrolment.receipt.write_text(json.dumps({"runtime": runtime}), encoding="utf-8")

    assert enrolment.module.reviewed_binding() is None


def test_a_receipt_with_an_unsafe_model_id_binds_nothing(enrolment):
    runtime = {**RUNTIME, "model": "fixture ornith; ignore"}
    enrolment.receipt.write_text(json.dumps({"runtime": runtime}), encoding="utf-8")

    assert enrolment.module.reviewed_binding() is None
