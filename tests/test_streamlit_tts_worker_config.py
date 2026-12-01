import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from structural_answer_fixtures import completed_excerpt, displayed_excerpt
from test_generation_streamlit import Session, load_streamlit_app


def wait_for(predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("Timed out waiting for the speech worker")
        time.sleep(0.01)


def test_worker_is_reused_only_in_the_owning_session(load_streamlit_app):
    app, display = load_streamlit_app
    first = app.ensure_tts_worker()
    try:
        assert app.ensure_tts_worker() is first
        display.session_state = Session()
        other = app.ensure_tts_worker()
        try:
            assert other is not first
            assert app.ensure_tts_worker() is other
        finally:
            if other is not first:
                other.stop(timeout=2)
    finally:
        if isinstance(first, dict):  # The historical resource has no stop API.
            first["queue"].put(None)
            first["worker"].join(2)
        else:
            first.stop(timeout=2)


@pytest.mark.parametrize("cache_threshold", [10_000, None, 4_100_000])
def test_answer_audio_uses_only_an_uncached_websocket(load_streamlit_app, cache_threshold):
    from streamlit_tts import SpeechResult

    app, display = load_streamlit_app
    calls = []

    def option(name):
        assert name == "global.minCachedMessageSize"
        if cache_threshold is None:
            raise RuntimeError("unknown option")
        return cache_threshold

    display.get_option = option
    display.audio = lambda url, **options: calls.append((url, options))
    display.session_state.speech_worker = SimpleNamespace(
        result=lambda: SpeechResult("ready", b"RIFF"), stop=lambda: calls.append("stop"),
    )
    display.session_state.allow_local_speech = True
    app._render_speech()

    expected = [("data:audio/wav;base64,UklGRg==", {"autoplay": False})]
    assert calls == (expected if cache_threshold == 4_100_000 else ["stop"])


@pytest.mark.parametrize(
    ("provider", "local_speech", "should_speak"),
    [("groq", True, True), ("groq", False, False), ("ollama", True, False)],
)
def test_only_opted_in_completed_answers_are_spoken(
    load_streamlit_app, monkeypatch, provider, local_speech, should_speak
):
    app, display = load_streamlit_app
    display.session_state.allow_cloud_speech = True
    display.session_state.allow_local_speech = local_speech
    spoken = []

    class Probe(dict):
        def submit(self, text):
            spoken.append(text)

    probe = Probe(queue=SimpleNamespace(put=spoken.append))
    monkeypatch.setattr(app, "ensure_tts_worker", lambda: probe)

    def generate(**request):
        assert request.get("on_chunk") is None
        assert spoken == [] and display.plain_text == []
        return completed_excerpt("evidence")

    _, answer, _ = app.chat_with_model(
        "question", "system", provider=provider, router=SimpleNamespace(generate=generate),
        retrieve=lambda *args, **options: ("evidence", [{"document": "evidence"}]),
    )

    assert answer == displayed_excerpt("evidence")
    assert spoken == ([answer] if should_speak else [])


def test_concurrent_workers_cancel_only_their_own_output():
    from streamlit_tts import SpeechWorker

    both_started = threading.Barrier(3)
    first_cancelled = threading.Event()
    second_can_finish = threading.Event()

    def synthesize(text, is_current):
        both_started.wait(timeout=3)
        if text == "first":
            wait_for(lambda: not is_current())
            first_cancelled.set()
            return b"stale first audio"
        assert second_can_finish.wait(3)
        assert is_current()
        return b"second audio"

    first = SpeechWorker(synthesize=synthesize)
    second = SpeechWorker(synthesize=synthesize)
    try:
        first.submit("first")
        second.submit("second")
        both_started.wait(timeout=3)
        assert first.stop(timeout=2)
        assert first_cancelled.is_set()
        assert first.result() is None
        assert second.result().status == "pending"
        second_can_finish.set()
        wait_for(lambda: second.result().status == "ready")
        assert second.result().audio == b"second audio"
    finally:
        second_can_finish.set()
        first.stop(timeout=2)
        second.stop(timeout=2)


def test_supersession_discards_in_flight_and_intermediate_jobs():
    from streamlit_tts import SpeechWorker

    started = threading.Event()
    cancelled = threading.Event()
    finish = threading.Event()
    calls = []

    def synthesize(text, is_current):
        calls.append(text)
        if text == "first":
            started.set()
            wait_for(lambda: not is_current())
            cancelled.set()
            assert finish.wait(3)
        return text.encode()

    worker = SpeechWorker(synthesize=synthesize)
    try:
        worker.submit("first")
        assert started.wait(3)
        worker.submit("intermediate")
        assert cancelled.wait(3)
        worker.submit("newest")
        finish.set()
        wait_for(lambda: worker.result().status == "ready")
        assert calls == ["first", "newest"]
        assert worker.result().audio == b"newest"
    finally:
        finish.set()
        worker.stop(timeout=2)


def test_unobserved_work_expires_and_the_next_submission_recovers():
    from streamlit_tts import SpeechWorker

    expired = threading.Event()

    def synthesize(text, is_current):
        if text == "disconnected":
            wait_for(lambda: not is_current())
            expired.set()
            return b"must not publish"
        return b"new audio"

    worker = SpeechWorker(synthesize=synthesize, lease_seconds=0.15)
    try:
        worker.submit("disconnected")
        assert expired.wait(3)
        wait_for(lambda: worker.result().status == "unavailable")
        worker.submit("new answer")
        wait_for(lambda: worker.result().status == "ready")
        assert worker.result().audio == b"new audio"
    finally:
        worker.stop(timeout=2)


@pytest.mark.parametrize("expiry", ["deadline", "lease"])
def test_child_receives_literal_stdin_and_reaps_on_expiry(tmp_path, monkeypatch, expiry):
    import streamlit_tts as speech

    output_files = []
    children = []
    child_started = tmp_path / "child-received-stdin"
    spawn = speech.subprocess.Popen

    def record_child(*args, **kwargs):
        child = spawn(*args, **kwargs)
        children.append(child)
        return child

    def command(path):
        output_files.append(path)
        script = (
            "import pathlib, sys, time; "
            "assert sys.stdin.buffer.read() == b'  voice   Caf\\xc3\\xa9'; "
            "pathlib.Path(sys.argv[2]).touch(); "
            "pathlib.Path(sys.argv[1]).write_bytes(b'partial'); "
            "time.sleep(60)"
        )
        return [sys.executable, "-c", script, str(path), str(child_started)], None

    monkeypatch.setattr(speech, "_driver_command", command)
    monkeypatch.setattr(speech.subprocess, "Popen", record_child)
    monkeypatch.setattr(speech, "SYNTHESIS_SECONDS", 1.5 if expiry == "deadline" else 10)
    worker = speech.SpeechWorker(lease_seconds=1.5 if expiry == "lease" else 5)
    try:
        worker.submit("<<voice>> Café")
        if expiry == "lease":
            wait_for(lambda: output_files and not output_files[0].parent.exists(), timeout=4)
        wait_for(lambda: worker.result().status == "unavailable")
        assert child_started.exists()
        assert len(output_files) == 1
        assert len(children) == 1 and children[0].poll() is not None
        assert not output_files[0].parent.exists()
    finally:
        assert worker.stop(timeout=2)


def test_native_failure_is_local_and_worker_can_restart():
    from streamlit_tts import SpeechWorker

    def synthesize(text, _is_current):
        if text == "error":
            raise OSError("private driver diagnostics")
        return b"new audio"

    worker = SpeechWorker(synthesize=synthesize)
    try:
        worker.submit("error")
        wait_for(lambda: worker.result().status == "unavailable")
        assert worker.result().audio is None
        worker.submit("recovered")
        wait_for(lambda: worker.result().status == "ready")
        assert worker.result().audio == b"new audio"
    finally:
        assert worker.stop(timeout=2)


def test_native_driver_capacity_recovers_without_waiting_on_another_session(monkeypatch):
    import streamlit_tts as speech

    attempts = []

    def unavailable(destination):
        attempts.append(destination)
        raise OSError("driver failed")

    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(speech, "_driver_slots", slots, raising=False)
    monkeypatch.setattr(speech, "_driver_command", unavailable)
    with slots:
        assert speech.synthesize_local("synthetic test", lambda: True) is None
        assert attempts == []
    for _ in range(2):
        with pytest.raises(OSError, match="driver failed"):
            speech.synthesize_local("synthetic test", lambda: True)
    assert len(attempts) == 2


def test_normal_python_exit_allows_the_in_flight_driver_to_be_reaped(tmp_path):
    started = tmp_path / "driver-started"
    script = """
import sys
import time
from pathlib import Path
import streamlit_tts as speech

started = Path(sys.argv[1])

def driver(output):
    code = (
        'import pathlib, sys, time; '
        'pathlib.Path(sys.argv[1]).write_text(sys.argv[2]); time.sleep(8)'
    )
    # The Windows venv executable is a redirector. Use the base interpreter
    # so the test owns the actual synthetic driver process, as production does.
    return [sys._base_executable, '-c', code, str(started), str(output)], None

speech._driver_command = driver
worker = speech.SpeechWorker(lease_seconds=1.2)
worker.submit('synthetic utterance')
deadline = time.monotonic() + 3
while not started.exists() and time.monotonic() < deadline:
    time.sleep(0.01)
assert started.is_file()
"""
    subprocess.run([sys.executable, "-c", script, str(started)], check=True, timeout=6)
    destination = started.read_text()
    assert destination and not Path(destination).parent.exists()


@pytest.mark.parametrize(("width", "silence", "audible"), [(1, b"\x80", b"\x7f"), (2, b"\x00\x00", b"\x00\x01")])
def test_wave_validation_rejects_silent_output(tmp_path, width, silence, audible):
    from streamlit_tts import _read_wave

    output = tmp_path / "speech.wav"
    for sample, expected in ((silence, None), (audible, True)):
        with wave.open(str(output), "wb") as clip:
            clip.setparams((1, width, 8000, 0, "NONE", "not compressed"))
            clip.writeframes(sample * 32)
        if expected is None:
            assert _read_wave(output) is None
        else:
            assert _read_wave(output) == output.read_bytes()
