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

    journal = journal_path(store, state_dir)
    if os.name == "nt":
        # Exercise normalization when the per-store directory already has a
        # broad explicit grant.  The production path must replace it before
        # the first journal is published, rather than merely adding its own
        # user and LocalSystem entries.
        journal.parent.mkdir(parents=True, exist_ok=True)
        system32 = Path(os.environ["SystemRoot"]) / "System32"
        subprocess.run(
            [system32 / "icacls.exe", journal.parent, "/grant:r", "*S-1-5-32-545:(OI)(CI)RX"],
            capture_output=True, timeout=15, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

    payload = {"target": "synthetic", "documents": ["offline fixture"]}
    save(store, state_dir, payload)
    assert is_pending(store, state_dir)
    assert load(store, state_dir) == payload
    assert not is_pending(tmp_path / "different", state_dir)
    with pytest.raises(StateError):
        save(store, state_dir, {"target": "other"})
    assert load(store, state_dir) == payload

    if os.name == "posix":
        assert stat.S_IMODE(journal.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(journal.stat().st_mode) == 0o600
    elif os.name == "nt":
        powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        acl_script = r'''
$ErrorActionPreference = 'Stop'
$token = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$system = 'S-1-5-18'
$expectedCount = @($token, $system | Select-Object -Unique).Count
$directory = [System.IO.Directory]::GetAccessControl($env:ELRAG_TEST_STATE)
if (-not $directory.AreAccessRulesProtected) { exit 11 }
$direct = @($directory.GetAccessRules($true, $false, [System.Security.Principal.SecurityIdentifier]))
$directorySids = New-Object 'System.Collections.Generic.HashSet[string]'
foreach ($rule in $direct) {
    $sid = $rule.IdentityReference.Value
    [void]$directorySids.Add($sid)
    if ($sid -ne $token -and $sid -ne $system) { exit 12 }
    if ($rule.AccessControlType -ne [System.Security.AccessControl.AccessControlType]::Allow) { exit 13 }
}
if ($directorySids.Count -ne $expectedCount -or -not $directorySids.Contains($token) -or -not $directorySids.Contains($system)) { exit 14 }

$file = [System.IO.File]::GetAccessControl($env:ELRAG_TEST_JOURNAL)
$inherited = @($file.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
$fileSids = New-Object 'System.Collections.Generic.HashSet[string]'
foreach ($rule in $inherited) {
    $sid = $rule.IdentityReference.Value
    [void]$fileSids.Add($sid)
    if (-not $rule.IsInherited -or ($sid -ne $token -and $sid -ne $system)) { exit 15 }
}
if ($fileSids.Count -ne $expectedCount -or -not $fileSids.Contains($token) -or -not $fileSids.Contains($system)) { exit 16 }
Write-Output 'ACL_OK'
'''
        result = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command", acl_script],
            env={**os.environ, "ELRAG_TEST_STATE": str(journal.parent),
                 "ELRAG_TEST_JOURNAL": str(journal)},
            capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0, f"ACL_CHECK_FAILED_{result.returncode}"
        assert result.stdout.strip() == "ACL_OK"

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
