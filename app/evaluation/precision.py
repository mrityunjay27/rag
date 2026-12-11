from app.retrieval.search.vector_search import vector_search


def calculate_precision_at_k(
    query: str,
    expected_evidence: str,
    k: int,
) -> float:
    """Return the fraction of top-k chunks containing `expected_evidence`."""

    results = vector_search(
        query=query,
        top_k=k,
        similarity_threshold=0.0,
    )

    if not results:
        return 0.0

    relevant_chunks = 0

    for child_id, content, source, chunk_index, parent_id, similarity in results:

        if expected_evidence.lower() in content.lower():
            relevant_chunks += 1

    return relevant_chunks / len(results)
