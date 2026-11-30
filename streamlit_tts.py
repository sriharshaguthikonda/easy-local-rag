"""Session-owned synthesis for Streamlit. Only its script thread renders audio."""

import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path


MAX_SPEECH_CHARS = 800
MAX_AUDIO_BYTES = 3_000_000
SYNTHESIS_SECONDS = 15
OBSERVER_LEASE_SECONDS = 5
_POLL_SECONDS = 0.1
_driver_slots = threading.BoundedSemaphore(4)

# Use literal text and choose a built-in voice. The machine-wide default can
# point to a third-party engine that starts a service or cannot export WAV.
_WINDOWS_SPEAK = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$speaker = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $voices = $speaker.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Id -like 'TTS_MS_*'
    }
    $voice = $voices | Where-Object { $_.VoiceInfo.Culture.Name -eq 'en-US' } |
        Select-Object -First 1
    if (-not $voice) { $voice = $voices | Select-Object -First 1 }
    if (-not $voice) { exit 2 }
    $speaker.SelectVoice($voice.VoiceInfo.Name)
    $reader = [IO.StreamReader]::new([Console]::OpenStandardInput(), [Text.Encoding]::UTF8)
    $speaker.SetOutputToWaveFile($env:EASY_RAG_SPEECH_WAV)
    $speaker.Speak($reader.ReadToEnd())
} finally {
    $speaker.Dispose()
}
"""

_DRIVER_ENV = {
    "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "TEMP", "TMP", "TMPDIR",
    "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "LANG", "LC_ALL",
}


@dataclass(frozen=True)
class SpeechResult:
    status: str
    audio: bytes | None = None


def _driver_command(destination):
    env = {name: value for name, value in os.environ.items() if name.upper() in _DRIVER_ENV}
    if sys.platform == "win32":
        root = Path(os.environ["SystemRoot"])
        powershell = root / "System32/WindowsPowerShell/v1.0/powershell.exe"
        env["EASY_RAG_SPEECH_WAV"] = str(destination)
        return [str(powershell), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_SPEAK], env
    if sys.platform.startswith("linux"):
        executable = shutil.which("espeak-ng") or shutil.which("espeak")
        if executable:
            return [str(Path(executable).resolve()), "--stdin", "-b", "1", "-w", str(destination)], env
    raise OSError("No supported local speech driver")


def _wait_for_driver(process, payload, destination, deadline, is_current):
    try:
        while is_current() and time.monotonic() < deadline:
            try:
                process.communicate(payload, timeout=_POLL_SECONDS)
            except subprocess.TimeoutExpired:
                # communicate has already written stdin. Subsequent waits must
                # pass no input so the utterance can never be submitted twice.
                payload = None
                if destination.exists() and destination.stat().st_size > MAX_AUDIO_BYTES:
                    return False
            else:
                return process.returncode == 0 and is_current() and time.monotonic() < deadline
        return False
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


def _read_wave(destination):
    with destination.open("rb") as output:
        audio = output.read(MAX_AUDIO_BYTES + 1)
    if len(audio) > MAX_AUDIO_BYTES:
        return None
    with wave.open(io.BytesIO(audio), "rb") as clip:
        sample_width = clip.getsampwidth()
        frame_size = sample_width * clip.getnchannels()
        expected = clip.getnframes() * frame_size
        if not expected or expected > len(audio):
            return None
        frames = clip.readframes(clip.getnframes())
        if len(frames) != expected:
            return None
        silent = frames.count(128) == expected if sample_width == 1 else not any(frames)
        if silent:
            return None
    return audio


def synthesize_local(text, is_current):
    """Render plain text to a bounded WAV, then reap the child and remove its files."""
    text = text[:MAX_SPEECH_CHARS].translate(str.maketrans({"<": " ", ">": " ", "\x00": " "}))
    if not text.strip() or not is_current():
        return None
    payload = text.encode("utf-8", errors="replace")
    deadline = time.monotonic() + SYNTHESIS_SECONDS
    # Admission limits OS speech processes. Jobs and results remain session-owned.
    if not _driver_slots.acquire(blocking=False):
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="easy-rag-speech-") as work:
            destination = Path(work) / "speech.wav"
            command, env = _driver_command(destination)
            if not is_current():
                return None
            with subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                cwd=work, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as process:
                if not _wait_for_driver(process, payload, destination, deadline, is_current):
                    return None
            return _read_wave(destination)
    finally:
        _driver_slots.release()


class SpeechWorker:
    """One active utterance and at most its newest replacement, owned by one session."""

    def __init__(self, *, synthesize=None, lease_seconds=OBSERVER_LEASE_SECONDS):
        self._synthesize = synthesize if synthesize is not None else synthesize_local
        self._lease_seconds = lease_seconds
        self._lock = threading.Lock()
        self._pending = None
        self._owner = None
        self._lease = 0.0
        self._result = None
        self._thread = None

    def submit(self, text):
        text = text[:MAX_SPEECH_CHARS]
        if not text.strip():
            return
        with self._lock:
            self._owner = object()
            self._pending = (self._owner, text)
            self._lease = time.monotonic() + self._lease_seconds
            self._result = SpeechResult("pending")
            if self._thread is None:
                # Let bounded synthesis reap its child on orderly interpreter exit.
                worker = threading.Thread(target=self._run, daemon=False, name="streamlit-speech")
                try:
                    worker.start()
                except RuntimeError:
                    self._pending = None
                    self._result = SpeechResult("unavailable")
                else:
                    self._thread = worker

    def result(self):
        """Observe the result and renew an unexpired pending job's browser lease."""
        with self._lock:
            now = time.monotonic()
            if self._result and self._result.status == "pending" and now < self._lease:
                self._lease = now + self._lease_seconds
            return self._result

    def stop(self, *, timeout=0):
        """Revoke pending and finished speech, optionally waiting for the child to exit."""
        with self._lock:
            self._owner = self._pending = self._result = None
            worker = self._thread
        if worker is None:
            return True
        if timeout:
            worker.join(timeout)
        return not worker.is_alive()

    def _is_current(self, job):
        with self._lock:
            return self._owner is job and time.monotonic() < self._lease

    def _run(self):
        try:
            while True:
                with self._lock:
                    if self._pending is None:
                        self._thread = None
                        return
                    job, text = self._pending
                    self._pending = None
                try:
                    audio = self._synthesize(text, lambda: self._is_current(job))
                except Exception:
                    audio = None
                with self._lock:
                    if self._owner is job:
                        if audio and time.monotonic() < self._lease:
                            self._result = SpeechResult("ready", audio)
                        else:
                            self._result = SpeechResult("unavailable")
        finally:
            with self._lock:
                if self._thread is threading.current_thread():
                    self._thread = self._pending = None
                    if self._result is not None and self._result.status == "pending":
                        self._result = SpeechResult("unavailable")
