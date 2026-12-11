from app.retrieval.search.vector_search import vector_search


def calculate_recall_at_k(
    query: str,
    expected_evidence: str,
    k: int,
) -> int:
    """Return 1 if `expected_evidence` appears in any of the top-k chunks, else 0."""

    results = vector_search(
        query=query,
        top_k=k,
        similarity_threshold=0.0,
    )

    for child_id, content, source, chunk_index, parent_id, similarity in results:

        if expected_evidence.lower() in content.lower():
            return 1

    return 0
