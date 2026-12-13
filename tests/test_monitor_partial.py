import pytest
import live_monitor as m


def test_partial_write(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text("aaa")
    (tmp_path / "b.txt").write_text("bbb")
    batch = {}
    for fn in ("a.txt", "b.txt"):
        source, chunks = m.prepare(tmp_path, fn, set())
        batch.update({k: (v, source) for k, v in chunks.items()})

    stored = set()
    first = True

    def fake(selection, model, ids, values=None):
        nonlocal first
        missing = [i for i in ids if i not in stored]
        if values is not None:
            if first:
                first = False
                if missing:
                    stored.add(missing[0])
                raise OSError("partial")
            stored.update(missing)
        return missing

    monkeypatch.setattr(m, "watcher_chunks", fake)
    calls = []

    def embed(text):
        calls.append(text)
        return [1.0]

    with pytest.raises(OSError):
        m.publish({}, embed, 1, batch)
    n = len(calls)
    assert m.publish({}, embed, 1, batch) == 1
    assert len(calls) == n + 1
    assert m.publish({}, embed, 1, batch) == 0
    assert len(calls) == n + 1
