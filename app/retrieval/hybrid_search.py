from app.retrieval.vector_search import vector_search
from app.retrieval.keyword_search import keyword_search


def reciprocal_rank_fusion(
    vector_results: list[tuple],
    keyword_results: list[tuple],
    k: int = 60,
) -> list[tuple]:
    """Fuse two ranked result lists with Reciprocal Rank Fusion.

    Chunks are keyed by `(source, chunk_index)`. Each chunk scores
    `sum(1 / (k + rank))` across both lists; higher `k` flattens rank
    differences. Returned order is descending by RRF score.

    Returns `(chunk, rrf_score)` pairs.
    """

    scores = {}
    documents = {}

    # Process vector search results
    for rank, result in enumerate(vector_results, start=1):

        content, source, chunk_index, similarity = result

        key = (source, chunk_index)

        documents[key] = result

        scores[key] = scores.get(key, 0) + (
            1 / (k + rank)
        )

    # Process keyword search results
    for rank, result in enumerate(keyword_results, start=1):

        content, source, chunk_index, score = result

        key = (source, chunk_index)

        documents[key] = result

        scores[key] = scores.get(key, 0) + (
            1 / (k + rank)
        )

    # Sort documents by combined RRF score
    ranked_documents = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    results = []

    for key, rrf_score in ranked_documents:

        result = documents[key]

        results.append(
            (
                result,
                rrf_score,
            )
        )

    return results

def hybrid_search(
    query: str,
    top_k: int = 5,
    similarity_threshold: float = 0.0,
    source: str | None = None,
    tenant_id: str | None = None,
    document_type: str | None = None,
) -> list[tuple]:
    """Run vector + keyword search and fuse results with RRF.

    Applies the same `source`, `tenant_id`, and `document_type` filters to
    both branches, then returns up to `2 * top_k` unique `(chunk, rrf_score)`
    candidates (not yet trimmed to `top_k`).
    """

    vector_results = vector_search(
        query=query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        source=source,
        tenant_id=tenant_id,
        document_type=document_type,
    )

    keyword_results = keyword_search(
        query=query,
        top_k=top_k,
        source=source,
        tenant_id=tenant_id,
        document_type=document_type,
    )

    return reciprocal_rank_fusion(
        vector_results=vector_results,
        keyword_results=keyword_results,
    )