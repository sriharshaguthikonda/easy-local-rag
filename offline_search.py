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


def search_documents(collection, query, limit=5, *, where=None):
    """Rank stored document text by lexical relevance without a model call."""
    if limit <= 0 or not re.search(r"[^\W_]", query):
        return []

    from chroma_hybrid_retrieval import search_collection

    rows = search_collection(collection, query, top_k=limit, where=where)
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
