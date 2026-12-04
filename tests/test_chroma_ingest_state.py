import os
import sqlite3
import stat
import subprocess
from pathlib import Path

import pytest

from chroma_ingest_state import StateError, clear, is_pending, journal_path, load, save


def test_pending_record_requires_explicit_clear(tmp_path):
    store = tmp_path / "store"
    state_dir = tmp_path / "state"
    assert not is_pending(store, state_dir)
    assert not state_dir.exists()

    payload = {"target": "synthetic", "documents": ["offline fixture"]}
    save(store, state_dir, payload)
    assert is_pending(store, state_dir)
    assert load(store, state_dir) == payload
    assert not is_pending(tmp_path / "different", state_dir)
    with pytest.raises(StateError):
        save(store, state_dir, {"target": "other"})
    assert load(store, state_dir) == payload

    journal = journal_path(store, state_dir)
    if os.name == "posix":
        assert stat.S_IMODE(journal.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(journal.stat().st_mode) == 0o600
    elif os.name == "nt":
        powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command",
             "$acl = [System.IO.Directory]::GetAccessControl($env:ELRAG_TEST_STATE); "
             "if (-not $acl.AreAccessRulesProtected) { exit 1 }; "
             "$sids = $acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]); "
             "$owner = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value; "
             "if (@($sids.IdentityReference.Value | Where-Object { $_ -notin @('S-1-5-18', $owner) }).Count "
             "-or $owner -notin $sids.IdentityReference.Value) { exit 1 }"],
            env={**os.environ, "ELRAG_TEST_STATE": str(journal.parent)},
            capture_output=True, timeout=15, check=True,
        )

    clear(store, state_dir)
    assert not is_pending(store, state_dir)
    assert load(store, state_dir) is None


def test_changed_payload_fails_recovery_and_stays_fenced(tmp_path):
    store = tmp_path / "store"
    state_dir = tmp_path / "state"
    save(store, state_dir, {"target": "synthetic"})
    journal = journal_path(store, state_dir)
    connection = sqlite3.connect(journal)
    try:
        with connection:
            connection.execute("UPDATE pending SET payload = ? WHERE id = 1", ('{"target":"altered"}',))
    finally:
        connection.close()

    assert is_pending(store, state_dir)
    with pytest.raises(StateError):
        load(store, state_dir)


def test_failed_first_publication_leaves_no_pending_record(tmp_path, monkeypatch):
    store = tmp_path / "store"
    state_dir = tmp_path / "state"

    def disk_full(*_args):
        raise OSError("synthetic failure")

    with monkeypatch.context() as patches:
        patches.setattr("chroma_ingest_state.os.replace", disk_full)
        with pytest.raises(StateError):
            save(store, state_dir, {"target": "synthetic"})
    assert not is_pending(store, state_dir)
    save(store, state_dir, {"target": "synthetic"})
    assert is_pending(store, state_dir)
