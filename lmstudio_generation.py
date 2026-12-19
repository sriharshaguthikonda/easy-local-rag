"""Opt-in LM Studio generation on the maintained Chroma Qt path."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from tempfile import TemporaryDirectory

from generation_models import (
    GenerationError, GenerationProfile, _GenerationRouter,
    _raise_if_cancelled, _safe_model_id,
)
from token_budget import TokenCount, preserves_messages, text_messages, unknown


RENDER_PROBE = [
    {"role": "system", "content": "Native template verification."},
    {"role": "user", "content": "First turn: π.\n  Retain whitespace."},
    {"role": "assistant", "content": "Earlier answer."},
    {"role": "user", "content": "Last turn."},
]
_MAX_FRAME = 8 * 1024 * 1024
_DEFAULT_CONTEXT = 60_000
_PREDICTION_SECONDS_PER_TIER = 300
_RUNTIME_DIR = Path(__file__).resolve().with_name("lmstudio_runtime")


def _fail(code, message):
    return GenerationError(code, message, provider="lmstudio")


def _sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


_ENROLMENT_SCHEMA = 1
_ENROLMENT_FILE = "enrolled.json"
_RECEIPT = _RUNTIME_DIR / "context-calibration.json"
_ANALYSIS = _RUNTIME_DIR / "installed-runtime-verification.md"
_FOREMAN_SLOTS = Path("C:/AI/foreman/Claude/runs/local.slots")
_IDENTITY_FIELDS = (("modelKey", "model_key"), ("path", "model_path"), ("sizeBytes", "size_bytes"))


def state_directory():
    """Per-account enrolment state, kept beside the monitor's own state."""
    root = Path(
        os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME")
        or (Path.home() / ".local" / "state")
    )
    return root / "easy-local-rag" / "lmstudio"


def _file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reviewed_binding():
    """Return the deployment fields the reviewed calibration in this checkout supports.

    The evidence digests tie an enrolment to the exact receipt and analysis
    files, so a recalibration makes an older enrolment stale.
    """
    try:
        receipt = _RECEIPT.read_bytes()
        runtime = json.loads(receipt)["runtime"]
        highest = runtime["highestPassingTotal"]
        binding = dict(
            model_id=runtime["model"], context_tokens=runtime["reportedContext"],
            output_tokens=runtime["outputReserve"], generation_marker=runtime["generationMarker"],
            render_probe_sha256=runtime["renderProbeSha256"], framing_min=runtime["framingMin"],
            framing_max=runtime["framingMax"],
            calibrated_context=highest if highest > runtime["calibratedDefault"] else None,
            evidence_sha256=_file_digest(_ANALYSIS),
            no_truncation_evidence_sha256=hashlib.sha256(receipt).hexdigest(),
        )
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None
    if not all(isinstance(binding[key], str) and binding[key] for key in (
        "model_id", "generation_marker", "render_probe_sha256", "evidence_sha256",
    )) or not _safe_model_id(binding["model_id"]) == binding["model_id"]:
        return None
    if not all(type(binding[key]) is int for key in (
        "context_tokens", "output_tokens", "framing_min", "framing_max",
    )) or not (binding["calibrated_context"] is None or type(binding["calibrated_context"]) is int):
        return None
    return binding


def _runtime_environment():
    git_bash = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
    node, lms = shutil.which("node"), shutil.which("lms")
    if (os.name != "nt" or not git_bash.is_file() or not node or not lms
            or os.environ.get("LOCAL_SLOTS_DIR") or not _FOREMAN_SLOTS.is_dir()):
        raise _fail("provider_error", "The optional LM Studio runtime or shared Foreman slot is unavailable.")
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("NODE_", "BASH_ENV", "ENV", "NPM_", "GIT_CONFIG"))
           and "PROXY" not in key.upper() and not key.upper().endswith(("_KEY", "_TOKEN"))}
    env["MSYS2_ARG_CONV_EXCL"] = "*"
    return git_bash, Path(node), Path(lms), env


def _run_runtime(command, env, *, timeout):
    try:
        return subprocess.run(
            command, cwd=_RUNTIME_DIR, env=env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise _fail("model_unavailable", "The optional LM Studio runtime did not answer.") from None


def loaded_identity(model_id):
    """Return the live identity and loaded context of one model through the reviewed probe."""
    git_bash, node, lms, env = _runtime_environment()
    env["EASY_RAG_LMSTUDIO_MODEL"] = model_id
    completed = _run_runtime(
        [node.as_posix(), "--conditions=browser", (_RUNTIME_DIR / "context_probe.mjs").as_posix(), "--metadata"],
        env, timeout=30,
    )
    try:
        loaded = json.loads(completed.stdout.strip().splitlines()[-1])
        identity, context = loaded["identity"], loaded["context"]
        instance = identity["instanceReference"]
    except (ValueError, IndexError, KeyError, TypeError, RecursionError):
        raise _fail("model_unavailable", "The enrolled LM Studio model is not loaded.") from None
    if (completed.returncode != 0 or not isinstance(instance, str) or not instance
            or type(context) is not int or context <= 0):
        raise _fail("model_unavailable", "The enrolled LM Studio model is not loaded.")
    return identity, context


def _control_prediction(deployment):
    """Run the reviewed 256-token verification prediction under the shared lease.

    It ends normally with the three markers in order, which proves the live
    render, tokenizer parity, capacity echo and terminal receipt. The probe's
    one-token control is not usable with a model that opens with reasoning.
    """
    git_bash, node, lms, env = _runtime_environment()
    env.pop("EASY_RAG_LMSTUDIO_MODEL", None)
    env["EASY_RAG_PROBE_TARGET"] = "256"
    completed = _run_runtime(
        [git_bash.as_posix(), "--noprofile", "--norc", (_RUNTIME_DIR / "lease.sh").as_posix(),
         _FOREMAN_SLOTS.as_posix(), node.as_posix(), (_RUNTIME_DIR / "context_probe.mjs").as_posix(),
         lms.as_posix()],
        env, timeout=180,
    )
    if completed.returncode == 75:
        raise _fail("resource_busy", "The Foreman model slot is occupied or unavailable.")
    # Match JSON.stringify(identity) from context_probe.mjs. Deployment.identity()
    # emits the seven fields in the probe's order, including the live reference.
    identity = json.dumps(deployment.identity(), ensure_ascii=False, separators=(",", ":"))
    frames = []
    for line in completed.stdout.splitlines():
        try:
            result = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(result, dict) and result.get("phase") in ("prepared", "complete"):
            frames.append(result)
    if (completed.returncode != 0 or len(frames) != 2
            or [frame["phase"] for frame in frames] != ["prepared", "complete"]
            or any(frame.get("target") != 256 for frame in frames)
            or frames[0].get("instanceSha256") != _sha256(identity)
            or not deployment.capacity_matches(frames[0].get("loadedContext"))
            or frames[1].get("pass") is not True):
        raise _fail("incomplete", "The inspected LM Studio instance did not pass the control prediction.")


def _read_enrolment():
    try:
        record = json.loads((state_directory() / _ENROLMENT_FILE).read_bytes())
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(record, dict) or record.get("schema") != _ENROLMENT_SCHEMA:
        return None
    if not all(isinstance(record.get(key), str) and record[key] for key in (
        "model_id", "model_key", "model_path",
    )) or type(record.get("size_bytes")) is not int or record["size_bytes"] <= 0:
        return None
    return record


def _deployment(binding, record, identity):
    return Deployment(
        instance_reference=identity.get("instanceReference"), **binding,
        model_key=record["model_key"], model_path=record["model_path"], size_bytes=record["size_bytes"],
    )


def enrolment():
    """Return ``(deployment, state)`` for the local enrolment.

    States are ``ready``, ``unenrolled``, ``stale`` when the reviewed
    calibration changed, ``not_loaded`` and ``identity_changed``. Every
    failure returns no deployment.
    """
    record = _read_enrolment()
    if record is None:
        return None, "unenrolled"
    binding = reviewed_binding()
    if binding is None or any(record.get(key) != value for key, value in binding.items()):
        return None, "stale"
    try:
        identity, context = loaded_identity(record["model_id"])
    except GenerationError:
        return None, "not_loaded"
    deployment = _deployment(binding, record, identity)
    if not deployment.matches(identity) or not deployment.capacity_matches(context):
        return None, "identity_changed"
    return (deployment, "ready") if deployment.valid() else (None, "stale")


def _smoke_passed(receipt_digest, output_tokens):
    """Check the three Qt outcomes in the same receipt as the local binding."""
    try:
        raw = _RECEIPT.read_bytes()
        if hashlib.sha256(raw).hexdigest() != receipt_digest:
            return False
        smoke = json.loads(raw)["liveSmoke"]
        runs = smoke["runs"]
        required = {"answerable", "insufficient", "quoted-instruction"}
        return (
            smoke["fixtures"] == "tests/lmstudio_smoke_fixtures.json"
            and smoke["maxOutputTokens"] == output_tokens
            and isinstance(runs, list) and len(runs) == len(required)
            and all(row["pass"] is True for row in runs)
            and {row["fixture"] for row in runs} == required
        )
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return False


def enrolled_deployment():
    """Expose only an enrolled deployment with reviewed Qt smoke evidence."""
    try:
        deployment, _ = enrolment()
        if deployment and _smoke_passed(deployment.no_truncation_evidence_sha256, deployment.output_tokens):
            return deployment
    except Exception:
        return None
    return None


def enrol(*, replace=False):
    """Bind the reviewed calibration to the loaded model after a passing control prediction."""
    binding = reviewed_binding()
    if binding is None:
        raise _fail("provider_error", "No reviewed LM Studio calibration is available.")
    identity, context = loaded_identity(binding["model_id"])
    record = {"schema": _ENROLMENT_SCHEMA, **binding, **{
        key: identity.get(live) for live, key in _IDENTITY_FIELDS}}
    deployment = _deployment(binding, record, identity)
    if not (deployment.valid() and deployment.matches(identity) and deployment.capacity_matches(context)):
        raise _fail("model_unavailable", "The loaded LM Studio model does not match the reviewed calibration.")
    _control_prediction(deployment)
    target = state_directory() / _ENROLMENT_FILE
    text = json.dumps(record, indent=1, sort_keys=True) + "\n"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if replace:
            with TemporaryDirectory(dir=target.parent) as directory:
                temporary = Path(directory) / target.name
                temporary.write_text(text, encoding="utf-8")
                os.replace(temporary, target)
        else:
            try:
                with target.open("x", encoding="utf-8") as file:
                    file.write(text)
            except FileExistsError:
                raise _fail("resource_busy", "An LM Studio enrolment already exists. Remove it or re-enrol.") from None
    except OSError:
        raise _fail("provider_error", "Could not save the local LM Studio enrolment.") from None
    return record


def _main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    try:
        if arguments in (["--enrol"], ["--re-enrol"]):
            record = enrol(replace=arguments == ["--re-enrol"])
            passed = _smoke_passed(record["no_truncation_evidence_sha256"], record["output_tokens"])
            print(json.dumps({"state": "ready", "model_id": record["model_id"], "smoke_passed": passed}))
            return 0
        if arguments == ["--status"]:
            deployment, state = enrolment()
            passed = deployment is not None and _smoke_passed(
                deployment.no_truncation_evidence_sha256, deployment.output_tokens,
            )
            print(json.dumps({"state": state, "smoke_passed": passed}))
            return 0
    except GenerationError as error:
        print(json.dumps({"state": "failed", "code": error.code, "message": str(error)}))
        return 1
    print("Usage: python lmstudio_generation.py --enrol | --re-enrol | --status", file=sys.stderr)
    return 2


@dataclass(frozen=True, slots=True)
class Deployment:
    """A binding derived from reviewed local runtime evidence.

    The router validates this binding before sending a request to the
    instance identified by the current local probe.
    """

    model_id: str
    model_key: str
    model_path: str
    size_bytes: int
    instance_reference: str
    context_tokens: int
    output_tokens: int
    generation_marker: str
    render_probe_sha256: str
    framing_min: int
    framing_max: int
    evidence_sha256: str
    context_ceiling: int | None = None
    no_truncation_evidence_sha256: str | None = None
    calibrated_context: int | None = None

    def valid(self):
        return (
            _safe_model_id(self.model_id) == self.model_id
            and all(isinstance(value, str) and value.strip() and len(value) <= 1024 for value in (
                self.model_id, self.model_key, self.model_path, self.instance_reference,
                self.generation_marker,
            ))
            and all(type(value) is int for value in (
                self.size_bytes, self.context_tokens, self.output_tokens, self.framing_min,
                self.framing_max,
            ))
            and self.size_bytes > 0
            and 0 < self.output_tokens < self.context_tokens
            and (self.context_ceiling is None or (
                type(self.context_ceiling) is int and self.output_tokens < self.context_ceiling <= self.context_tokens
                and (self.context_ceiling <= _DEFAULT_CONTEXT or self.calibrated_context is not None)
            ))
            and (self.calibrated_context is None or (
                type(self.calibrated_context) is int
                and self.output_tokens < self.calibrated_context < self.context_tokens
                and (self.context_ceiling is None or self.context_ceiling <= self.calibrated_context)
                and self.no_truncation_evidence_sha256 is not None
            ))
            and self.output_tokens < self.admitted_context
            and 0 <= self.framing_min <= self.framing_max < self.context_tokens
            and all(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) for value in (
                self.evidence_sha256, self.render_probe_sha256,
            ))
            and (self.no_truncation_evidence_sha256 is None or (
                (self.calibrated_context is not None
                 or (self.context_ceiling is not None and self.context_ceiling < self.context_tokens))
                and isinstance(self.no_truncation_evidence_sha256, str)
                and re.fullmatch(r"[a-f0-9]{64}", self.no_truncation_evidence_sha256)
                and self.no_truncation_evidence_sha256 != self.evidence_sha256
                and self.no_truncation_evidence_sha256 != self.render_probe_sha256
            ))
        )

    def identity(self):
        return {
            "identifier": self.model_id, "modelKey": self.model_key,
            "path": self.model_path, "sizeBytes": self.size_bytes,
            "instanceReference": self.instance_reference, "deviceIdentifier": None,
            "format": "gguf",
        }

    def matches(self, metadata):
        return (
            isinstance(metadata, dict)
            and all(key in metadata and type(metadata[key]) is type(value) and metadata[key] == value
                    for key, value in self.identity().items())
        )

    def capacity_matches(self, value):
        return type(value) is int and value == self.context_tokens

    @property
    def admitted_context(self):
        return min(
            self.context_ceiling if self.context_ceiling is not None else _DEFAULT_CONTEXT,
            self.calibrated_context if self.calibrated_context is not None else self.context_tokens,
        )

    @property
    def prediction_timeout_seconds(self):
        tiers = 1 + (self.admitted_context - 1) // _DEFAULT_CONTEXT
        return _PREDICTION_SECONDS_PER_TIER * tiers


class _Bridge:
    def __init__(self, process, prediction_timeout_seconds):
        self.process = process
        self.prediction_timeout_seconds = prediction_timeout_seconds
        self.replies = queue.Queue(maxsize=2)

    def start_reader(self):
        def read():
            try:
                while line := self.process.stdout.readline(_MAX_FRAME + 1):
                    if len(line) > _MAX_FRAME or not line.endswith(b"\n"):
                        break
                    self.replies.put_nowait(json.loads(line))
                self.process.wait(timeout=2)
            except (OSError, ValueError, queue.Full, subprocess.TimeoutExpired):
                pass
            finally:
                try:
                    self.replies.put_nowait(None)
                except queue.Full:
                    pass

        threading.Thread(target=read, daemon=True, name="lmstudio-bridge-reader").start()

    def _write(self, packet):
        data = json.dumps(packet, ensure_ascii=True, allow_nan=False).encode("ascii") + b"\n"
        if len(data) > _MAX_FRAME:
            raise _fail("input_budget", "LM Studio request exceeds the bridge input limit.")
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def request(self, command, body, cancelled):
        _raise_if_cancelled(cancelled)
        deadline = time.monotonic() + (self.prediction_timeout_seconds if command == "predict" else 20)
        try:
            self._write({"command": command, **body})
        except OSError:
            if self.process.poll() == 75:
                raise _fail("resource_busy", "The Foreman model slot is occupied or unavailable.") from None
            raise
        while time.monotonic() < deadline:
            _raise_if_cancelled(cancelled)
            try:
                reply = self.replies.get(timeout=0.05)
            except queue.Empty:
                continue
            if reply is None and self.process.poll() == 75:
                raise _fail("resource_busy", "The Foreman model slot is occupied or unavailable.")
            if not isinstance(reply, dict) or reply.get("command") != command:
                break
            if reply.get("code") in {"resource_busy", "incomplete", "invalid_response",
                                      "model_unavailable", "unsupported_tool_output", "cancelled"}:
                raise _fail(reply["code"], "LM Studio rejected the local request.")
            if isinstance(reply.get("value"), dict):
                _raise_if_cancelled(cancelled)
                return reply["value"]
            break
        else:
            raise _fail("timeout", "LM Studio timed out.")
        raise _fail("provider_error", "The optional LM Studio bridge is unavailable.")

    def close(self):
        # EOF asks the bridge to abort. The separate lease owner stays alive
        # while the server may still be predicting, even if this caller exits.
        try:
            self.process.stdin.close()
        except OSError:
            pass


@contextmanager
def _native_session(deployment, cancelled):
    _raise_if_cancelled(cancelled)
    git_bash, node, lms, env = _runtime_environment()
    process = subprocess.Popen(
        [str(git_bash), "--noprofile", "--norc", (_RUNTIME_DIR / "lease.sh").as_posix(),
         _FOREMAN_SLOTS.as_posix(), node.as_posix(), (_RUNTIME_DIR / "bridge.mjs").as_posix(),
         lms.as_posix()],
        cwd=_RUNTIME_DIR, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    # The lease shell can outlive this caller while cancellation resolves.
    session = _Bridge(process, deployment.prediction_timeout_seconds)
    session.start_reader()
    try:
        yield session
    finally:
        session.close()


class LMStudioRouter(_GenerationRouter):
    provider = "lmstudio"

    def __init__(self, deployment=None, *, session_factory=_native_session):
        super().__init__(profile_rows={})
        self._deployment = deployment
        self._session_factory = session_factory
        self._transaction_lock = threading.Lock()
        self._session = None
        self._prepared = None

    def catalogue(self, refresh=False):
        deployment = self._deployment
        if not isinstance(deployment, Deployment) or not deployment.valid():
            return []
        return [GenerationProfile(
            id=deployment.model_id, provider=self.provider, classes=["chat"],
            quality="local", tier="local", input_usd_per_mtok=0, output_usd_per_mtok=0,
            context_tokens=deployment.admitted_context, output_tokens=deployment.output_tokens,
            priority=0, capabilities=["stream"],
        )]

    def generate(
        self, preferred=None, messages=None, strict=True, stream=True,
        max_output_tokens=1024, cancelled=None, on_chunk=None, *,
        text_only=False, answer_buffer_bytes=None, **options,
    ):
        _raise_if_cancelled(cancelled)
        deployment = self._deployment
        if not self.catalogue() or preferred != deployment.model_id:
            raise _fail("strict_pin", "An eligible, explicitly selected LM Studio deployment is required.")
        if (
            set(options) - {"mode", "provider", "task_class"}
            or options.get("provider", self.provider) != self.provider
            or options.get("mode", "local-chat") not in ("local", "local-chat")
            or options.get("task_class", "chat") != "chat"
            or not stream or not text_only or on_chunk is not None
            or type(answer_buffer_bytes) is not int or not 0 < answer_buffer_bytes <= 65_536
            or type(max_output_tokens) is not int or not 0 < max_output_tokens <= deployment.output_tokens
            or not text_messages(messages or [])
        ):
            raise _fail("invalid_request", "LM Studio requires a pinned, buffered local text request.")
        if not self._transaction_lock.acquire(blocking=False):
            raise _fail("resource_busy", "Another LM Studio request owns the shared model slot.")
        try:
            with self._session_factory(deployment, cancelled) as session:
                self._session = session
                self._cancelled = cancelled
                metadata = session.request("inspect", {
                    "identity": deployment.identity(),
                    "probe": RENDER_PROBE, "probeSha256": deployment.render_probe_sha256,
                    "generationMarker": deployment.generation_marker,
                    "context": deployment.context_tokens, "framingMax": deployment.framing_max,
                    "outputLimit": deployment.output_tokens, "admitContext": deployment.admitted_context,
                    "predictionTimeoutSeconds": deployment.prediction_timeout_seconds,
                }, cancelled)
                if not deployment.matches(metadata):
                    raise _fail("model_unavailable", "LM Studio loaded-model identity changed.")
                if not deployment.capacity_matches(metadata.get("effectiveContext")):
                    raise _fail("input_budget", "The verified LM Studio loaded context is unavailable.")
                return super().generate(
                    preferred=preferred, messages=messages, strict=True, stream=True,
                    max_output_tokens=max_output_tokens, cancelled=cancelled,
                    text_only=True, answer_buffer_bytes=answer_buffer_bytes, **options,
                )
        except GenerationError:
            raise
        except Exception:
            _raise_if_cancelled(cancelled)
            raise _fail("provider_error", "LM Studio local generation failed.") from None
        finally:
            self._session = None
            self._prepared = None
            self._cancelled = None
            self._transaction_lock.release()

    def _admission_inputs(self, profile, messages, options):
        deployment = self._deployment
        prepared = self._session.request("prepare", {"messages": messages}, self._cancelled)
        rendered = prepared.get("rendered")
        count = prepared.get("nativeTokens")
        prompt_sha = prepared.get("promptSha256")
        source = "LM Studio instance-bound effective loaded context"
        if (
            not deployment.capacity_matches(prepared.get("effectiveContext"))
            or not isinstance(rendered, str) or not rendered.endswith(deployment.generation_marker)
            or not preserves_messages(rendered[:-len(deployment.generation_marker)], messages)
            or _sha256(rendered) != prompt_sha
            or type(count) is not int or count <= 0
        ):
            self._prepared = None
            return unknown("LM Studio native rendering or tokenizer parity is unavailable"), None, source
        self._prepared = (copy.deepcopy(messages), prompt_sha, count)
        return TokenCount(
            count + deployment.framing_max,
            "conservative" if deployment.framing_min != deployment.framing_max else "exact",
            f"LM Studio native tokenizer and framing receipt sha256:{deployment.evidence_sha256}",
        ), deployment.admitted_context, source

    def _dispatch(
        self, profile, *, messages, stream, max_output_tokens, options, cancelled,
        on_chunk, text_only, answer_buffer_bytes,
    ):
        deployment = self._deployment
        prepared_messages, prompt_sha, native_count = self._prepared
        if messages != prepared_messages:
            raise _fail("input_budget", "The admitted LM Studio prompt changed.")
        terminal = self._session.request("predict", {
            "promptSha256": prompt_sha, "maxTokens": max_output_tokens,
            "answerBytes": answer_buffer_bytes,
        }, cancelled)
        _raise_if_cancelled(cancelled)
        if not deployment.matches(terminal.get("identity")):
            raise _fail("model_unavailable", "LM Studio terminal model identity changed.")
        stop = terminal.get("stopReason")
        if stop == "toolCalls":
            raise _fail("unsupported_tool_output", "LM Studio emitted an unexpected tool event.")
        truncation = terminal.get("truncated")
        if stop != "eosFound" or (
            truncation is not False
            and (truncation is not None or deployment.no_truncation_evidence_sha256 is None)
        ):
            raise _fail("incomplete", "LM Studio completion without truncation could not be established.")
        prompt_tokens, output_tokens = terminal.get("promptTokens"), terminal.get("outputTokens")
        answer = terminal.get("text")
        # The bridge verifies the live handle separately. Echoes can be absent
        # for a calibrated deployment, but any supplied values must agree.
        expected_echo = {
            "effectiveContext": deployment.context_tokens,
            "maxTokens": max_output_tokens,
            "overflow": "stopAtLimit",
        }
        conflicting_echo = any(
            type(terminal[key]) is not type(expected) or terminal[key] != expected
            for key, expected in expected_echo.items()
            if key in terminal
        )
        missing_echo = expected_echo.keys() - terminal.keys()
        if (
            conflicting_echo or (missing_echo and deployment.calibrated_context is None)
            or type(prompt_tokens) is not int
            or not native_count + deployment.framing_min <= prompt_tokens <= native_count + deployment.framing_max
            or type(output_tokens) is not int or not 0 < output_tokens <= max_output_tokens
            or not isinstance(answer, str) or not answer.strip()
            or len(answer.encode("utf-8")) > answer_buffer_bytes
        ):
            raise _fail("invalid_response", "LM Studio completion receipts did not match admission.")
        return answer, profile.id, {"input_tokens": prompt_tokens, "output_tokens": output_tokens}, "stop"


if __name__ == "__main__":
    sys.exit(_main())
