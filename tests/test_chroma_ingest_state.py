import os
import sqlite3
import stat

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

    if os.name == "posix":
        journal = journal_path(store, state_dir)
        assert stat.S_IMODE(journal.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(journal.stat().st_mode) == 0o600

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
