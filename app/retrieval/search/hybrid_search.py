from app.retrieval.search.vector_search import vector_search
from app.retrieval.search.keyword_search import keyword_search


def reciprocal_rank_fusion_many(
    ranked_lists: list[list[tuple]],
    k: int = 60,
) -> list[tuple]:
    """Fuse any number of ranked result lists with Reciprocal Rank Fusion.

    Each inner list is ordered best-first and contains
    `(id, content, source, chunk_index, parent_id, score)` tuples. Children
    are keyed by their own id, so repeats across lists accumulate score
    instead of duplicating and distinct children of the same parent stay
    separate until reranking. Returns `(chunk, rrf_score)` pairs sorted by
    RRF score.
    """

    scores = {}
    documents = {}

    for results in ranked_lists:

        for rank, result in enumerate(results, start=1):

            key = result[0]

            documents[key] = result

            scores[key] = scores.get(key, 0) + (
                1 / (k + rank)
            )

    ranked_documents = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    fused = []

    for key, rrf_score in ranked_documents:

        fused.append(
            (
                documents[key],
                rrf_score,
            )
        )

    return fused


def reciprocal_rank_fusion(
    vector_results: list[tuple],
    keyword_results: list[tuple],
    k: int = 60,
) -> list[tuple]:
    """Fuse vector + keyword result lists with Reciprocal Rank Fusion."""

    return reciprocal_rank_fusion_many(
        ranked_lists=[
            vector_results,
            keyword_results,
        ],
        k=k,
    )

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