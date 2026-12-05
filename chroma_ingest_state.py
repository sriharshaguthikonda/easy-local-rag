"""Private, durable record of the one in-flight mutation per Chroma store."""

import hashlib
import json
import os
import sqlite3
import stat
import subprocess
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

_MAX_PAYLOAD = 128 * 1024 * 1024
_CREATE_PENDING = (
    "CREATE TABLE pending (id INTEGER PRIMARY KEY CHECK (id = 1), "
    "payload TEXT NOT NULL, sha256 TEXT NOT NULL)"
)


class StateError(RuntimeError):
    """The recovery record could not be safely accessed."""


def journal_path(store, state_dir):
    canonical = os.path.normcase(str(Path(store).resolve()))
    key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return Path(state_dir).absolute() / "easy-local-rag" / "chroma-ingest" / key / "pending.sqlite3"


def _reparse(info):
    return bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _local_path(path, *, directory):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    regular_type = stat.S_ISDIR if directory else stat.S_ISREG
    if not regular_type(info.st_mode) or _reparse(info):
        raise StateError("invalid_recovery_state")
    return True


def _private_permissions(path):
    if os.name == "posix":
        info = path.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise StateError("invalid_recovery_state")


def _restrict_windows_directory(path):
    # Restrict this application's new per-store directory before storing any
    # content. Rollback journal sidecars inherit the directory's private ACL.
    powershell = (
        Path(os.environ["SystemRoot"])
        / "System32"
        / "WindowsPowerShell"
        / "v1.0"
        / "powershell.exe"
    )
    command = (
        "$ErrorActionPreference='Stop'; "
        "$sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value; "
        "$sddl='D:P(A;OICI;FA;;;SY)'; "
        "if ($sid -ne 'S-1-5-18') { $sddl += \"(A;OICI;FA;;;$sid)\" }; "
        "$acl=[Security.AccessControl.DirectorySecurity]::new(); "
        "$acl.SetSecurityDescriptorSddlForm($sddl,[Security.AccessControl.AccessControlSections]::Access); "
        "[IO.Directory]::SetAccessControl($env:ELRAG_JOURNAL_DIRECTORY,$acl)"
    )
    subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
        env={**os.environ, "ELRAG_JOURNAL_DIRECTORY": os.fspath(path)},
        capture_output=True, check=True, timeout=15,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def _create_database(path):
    path.parent.parent.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    if not _local_path(path.parent, directory=True):
        raise StateError("invalid_recovery_state")
    _private_permissions(path.parent)
    if os.name == "nt":
        _restrict_windows_directory(path.parent)

    # An interrupted initialization can leave an empty temporary file.
    # Publish the database name only once the empty schema is committed.
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".initialize-")
    os.close(fd)
    try:
        with closing(sqlite3.connect(temporary)) as database, database:
            _configure(database)
            database.execute(_CREATE_PENDING)
            database.execute("PRAGMA user_version = 1")
        os.replace(temporary, path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _configure(database):
    database.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_PAYLOAD + 4096)
    database.execute("PRAGMA trusted_schema = OFF")
    database.execute("PRAGMA synchronous = EXTRA")
    database.execute("PRAGMA secure_delete = ON")


def _validate_schema(database):
    version, = database.execute("PRAGMA user_version").fetchone()
    mode, = database.execute("PRAGMA journal_mode").fetchone()
    schema = database.execute("SELECT type, name, sql FROM sqlite_schema").fetchall()
    if version != 1 or mode != "delete" or schema != [("table", "pending", _CREATE_PENDING)]:
        raise StateError("invalid_recovery_state")


@contextmanager
def _database(store, state_dir, *, create=False):
    try:
        path = journal_path(store, state_dir)
        # Refuse junctions and symlinks in the application-controlled subtree.
        for directory in reversed(list(path.parents)[:3]):
            if not _local_path(directory, directory=True):
                break
        exists = _local_path(path, directory=False)
        if not exists and not create:
            yield None
            return
        if not exists:
            _create_database(path)

        _private_permissions(path.parent)
        _private_permissions(path)
        for suffix in ("-journal", "-wal", "-shm"):
            sidecar = path.with_name(path.name + suffix)
            if _local_path(sidecar, directory=False):
                _private_permissions(sidecar)
                if suffix != "-journal":
                    raise StateError("invalid_recovery_state")
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True, timeout=5)) as database:
            _configure(database)
            _validate_schema(database)
            with database:
                yield database
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, StopIteration,
            RuntimeError, subprocess.SubprocessError) as error:
        if isinstance(error, StateError):
            raise
        raise StateError("invalid_recovery_state") from error


def is_pending(store, state_dir):
    """Check the fence without loading documents or creating a recovery file."""
    with _database(store, state_dir) as database:
        return database is not None and database.execute("SELECT id FROM pending").fetchone() is not None


def save(store, state_dir, payload):
    """Commit the replay data before the first native write."""
    try:
        if not isinstance(payload, dict):
            raise ValueError
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        raw = text.encode("utf-8")
        if len(raw) > _MAX_PAYLOAD:
            raise ValueError
    except (ValueError, TypeError, RecursionError) as error:
        raise StateError("invalid_recovery_payload") from error

    with _database(store, state_dir, create=True) as database:
        database.execute(
            "INSERT INTO pending (id, payload, sha256) VALUES (1, ?, ?)",
            (text, hashlib.sha256(raw).hexdigest()),
        )


def load(store, state_dir):
    """Return the verified replay data, or None if there is no pending update."""
    with _database(store, state_dir) as database:
        if database is None:
            return None
        row = database.execute("SELECT payload, sha256 FROM pending WHERE id = 1").fetchone()
        if row is None:
            return None

        text, checksum = row
        raw = text.encode("utf-8") if isinstance(text, str) else b""
        if not raw or len(raw) > _MAX_PAYLOAD or hashlib.sha256(raw).hexdigest() != checksum:
            raise StateError("invalid_recovery_payload")
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise StateError("invalid_recovery_payload")
        return payload


def clear(store, state_dir):
    """Forget the pending record only after the native state was verified."""
    with _database(store, state_dir) as database:
        if database is None or database.execute("DELETE FROM pending WHERE id = 1").rowcount != 1:
            raise StateError("invalid_recovery_state")
