from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

model = CrossEncoder(MODEL_NAME)


def rerank(
    query: str,
    results: list[tuple],
    top_k: int | None = None,
) -> list[tuple]:
    """Re-score `(chunk, rrf_score)` child candidates with a cross-encoder.

    Pairs the query with each child's content, scores them, sorts descending,
    and trims to `top_k` when provided. Returns `(id, content, source,
    chunk_index, parent_id, rerank_score)` tuples; parent content is fetched
    afterwards.
    """

    if not results:
        return []

    pairs = []
    chunks = []

    for result, rrf_score in results:

        child_id, content, source, chunk_index, parent_id, score = result

        pairs.append((query, content))
        chunks.append((child_id, content, source, chunk_index, parent_id))

    scores = model.predict(pairs)

    reranked = []

    for (
        child_id,
        content,
        source,
        chunk_index,
        parent_id,
    ), score in zip(chunks, scores):

        reranked.append(
            (
                child_id,
                content,
                source,
                chunk_index,
                parent_id,
                float(score),
            )
        )

    reranked.sort(
        key=lambda item: item[5],
        reverse=True,
    )

    if top_k is not None:
        reranked = reranked[:top_k]

    return reranked
