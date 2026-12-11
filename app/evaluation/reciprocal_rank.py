from app.retrieval.search.vector_search import vector_search


def calculate_reciprocal_rank(
    query: str,
    expected_evidence: str,
    k: int,
) -> float:
    """Return 1/rank of the first top-k chunk containing `expected_evidence`, else 0.0."""

    results = vector_search(
        query=query,
        top_k=k,
        similarity_threshold=0.0,
    )

    for rank, (
        child_id,
        content,
        source,
        chunk_index,
        parent_id,
        similarity,
    ) in enumerate(results, start=1):

        if expected_evidence.lower() in content.lower():
            return 1 / rank

    return 0.0
