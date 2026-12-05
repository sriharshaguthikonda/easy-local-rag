import re


def open_local_collection(path, name):
    """Open an existing local corpus without an embedding function."""
    from chroma_hybrid_retrieval import open_existing_collection

    return open_existing_collection(path, name)


def reader_error_message(error):
    """Describe access failures without exposing paths or native worker errors."""
    from chroma_hybrid_retrieval import ChromaAccessError
    from embedding_contract import EmbeddingContractError

    if isinstance(error, EmbeddingContractError):
        return str(error)
    if not isinstance(error, ChromaAccessError):
        error = ChromaAccessError("unavailable_store")
    return f"{error.code}: {error}"


def search_evidence(collection, query, limit=5, *, where=None, embedding_model=None, embed=None):
    """Return guarded retrieval rows using lexical or opt-in hybrid ranking."""
    lexical = embedding_model is None and embed is None
    if lexical and (limit <= 0 or not re.search(r"[^\W_]", query)):
        return []
    if not lexical and (not embedding_model or not callable(embed)):
        from embedding_contract import EmbeddingContractError

        raise EmbeddingContractError("Hybrid retrieval requires a model and an embedder.")

    from chroma_hybrid_retrieval import search_collection

    if lexical:
        return search_collection(collection, query, top_k=limit, where=where)
    return search_collection(
        collection, query, top_k=limit, where=where, lexical_weight=1, vector_weight=1,
        embedding_model=embedding_model, embed=embed,
    )


def search_documents(collection, query, limit=5, *, where=None):
    """Rank stored document text by lexical relevance without a model call."""
    rows = search_evidence(collection, query, limit=limit, where=where)
    return [
        {
            "id": row["chunk_id"],
            "chunk_id": row["chunk_id"],
            "collection_id": row["collection_id"],
            "document": row["document"],
            "metadata": row["meta"],
            "relevance_score": row["bm25_score"],
        }
        for row in rows
    ]
