import sqlite3

import pytest

from chroma_lexical_index import Catalog, LexicalIndex, LexicalIndexError


def _catalog(path, *, rows, sequence=1):
    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT, database_id TEXT);
        CREATE TABLE databases (id TEXT PRIMARY KEY, name TEXT, tenant_id TEXT);
        CREATE TABLE tenants (id TEXT PRIMARY KEY, name TEXT);
        CREATE TABLE segments (id TEXT PRIMARY KEY, collection TEXT, scope TEXT);
        CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT, embedding_id TEXT, seq_id INTEGER);
        CREATE TABLE embedding_metadata (id INTEGER, key TEXT, string_value TEXT);
    """)
    connection.execute("INSERT INTO tenants VALUES ('tenant', 'default_tenant')")
    connection.execute("INSERT INTO databases VALUES ('database', 'default_database', 'tenant')")
    connection.execute("INSERT INTO collections VALUES ('collection', 'sample', 'database')")
    connection.execute("INSERT INTO segments VALUES ('metadata', 'collection', 'METADATA')")
    for number, (chunk_id, document) in enumerate(rows, 1):
        connection.execute(
            "INSERT INTO embeddings VALUES (?, 'metadata', ?, ?)", (number, chunk_id, sequence)
        )
        connection.execute(
            "INSERT INTO embedding_metadata VALUES (?, 'chroma:document', ?)", (number, document)
        )
    connection.commit()
    connection.close()


def test_persistent_index_reuses_current_revision_and_reconciles(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    database = store / "chroma.sqlite3"
    _catalog(database, rows=[("old", "oldlexeme text"), ("stay", "needle text")])

    with Catalog(store, "collection") as catalog:
        index = LexicalIndex(store, "collection", catalog.segment_id, catalog.identity, state_dir=tmp_path / "state")
        try:
            first = index.ensure(catalog)
            assert index.search('"oldlexeme"', 5) == {"old": pytest.approx(index.search('"oldlexeme"', 5)["old"])}
            assert index.ensure(catalog) == first
        finally:
            index.close()

    connection = sqlite3.connect(database)
    connection.execute("UPDATE embedding_metadata SET string_value = 'newlexeme text' WHERE id = 1")
    connection.execute("UPDATE embeddings SET seq_id = 2 WHERE id = 1")
    connection.commit()
    connection.close()
    with Catalog(store, "collection") as catalog:
        index = LexicalIndex(store, "collection", catalog.segment_id, catalog.identity, state_dir=tmp_path / "state")
        try:
            index.ensure(catalog)
            assert index.search('"oldlexeme"', 5) == {}
            assert set(index.search('"newlexeme"', 5)) == {"old"}
        finally:
            index.close()


def test_catalog_rejects_duplicate_source_ids(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    _catalog(store / "chroma.sqlite3", rows=[("same", "one"), ("same", "two")])
    with Catalog(store, "collection") as catalog:
        index = LexicalIndex(store, "collection", catalog.segment_id, catalog.identity, state_dir=tmp_path / "state")
        with pytest.raises(LexicalIndexError, match="duplicate"):
            index.ensure(catalog)
