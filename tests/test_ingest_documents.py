import hashlib

import pytest

from ingest_documents import IngestError, prepare_source, scan_sources, source_identifier, verify_source


def test_text_scope_fingerprints_and_unicode_offsets(tmp_path):
    source_text = ("caf\u00e9 \U0001f642 c\u0327" * 170) + "\r\nUnicode offsets"
    raw = b"\xef\xbb\xbf" + source_text.encode("utf-8")
    for name in ("a.txt", "b.TXT", "hidden.txt"):
        (tmp_path / name).write_bytes(raw)

    inventory = scan_sources(tmp_path, includes=("*.[tT][xX][tT]",), excludes=("hidden.txt",))
    assert inventory.complete and inventory.errors == 0
    assert [item.relative_path for item in inventory.sources] == ["a.txt", "b.TXT"]
    result = []
    normalized = source_text.replace("\r\n", "\n")
    for source in inventory.sources:
        assert source.raw_sha256 == hashlib.sha256(raw).hexdigest()
        sid = source_identifier(inventory.root_key, source.relative_path)
        chunks = prepare_source(source, sid)
        assert len(chunks) > 1
        assert chunks == prepare_source(source, sid)
        for chunk in chunks:
            start = chunk.metadata["elrag_offset"]
            end = chunk.metadata["elrag_end"]
            assert chunk.text == normalized[start:end]
            assert chunk.metadata["elrag_ingest_v"] == 1
        result.append({chunk.id for chunk in chunks})
    assert result[0].isdisjoint(result[1])


def test_unstable_or_invalid_encoding_is_not_publishable(tmp_path):
    path = tmp_path / "source.txt"
    path.write_bytes(b"known fixture")
    original = scan_sources(tmp_path).sources[0]
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(IngestError, match="source_changed"):
        verify_source(original)
    invalid = scan_sources(tmp_path).sources[0]
    with pytest.raises(IngestError):
        prepare_source(invalid, source_identifier(invalid.root_key, invalid.relative_path))
