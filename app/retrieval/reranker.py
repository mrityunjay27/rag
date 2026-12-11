from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

model = CrossEncoder(MODEL_NAME)


def rerank(
    query: str,
    results: list[tuple],
    top_k: int | None = None,
) -> list[tuple]:
    """Re-score `(chunk, rrf_score)` candidates with a cross-encoder.

    Pairs the query with each chunk, scores them, sorts descending, and trims
    to `top_k` when provided. Returns `(content, source, chunk_index,
    rerank_score)` tuples.
    """

    if not results:
        return []

    pairs = []
    chunks = []

    for result, rrf_score in results:

        content, source, chunk_index, score = result

        pairs.append((query, content))
        chunks.append((content, source, chunk_index))

    scores = model.predict(pairs)

    reranked = []

    for (content, source, chunk_index), score in zip(chunks, scores):

        reranked.append(
            (
                content,
                source,
                chunk_index,
                float(score),
            )
        )

    reranked.sort(
        key=lambda item: item[3],
        reverse=True,
    )

    if top_k is not None:
        reranked = reranked[:top_k]

    return reranked
