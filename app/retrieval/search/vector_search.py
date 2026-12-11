from app.db.database import get_connection

from app.embeddings.embedder import generate_embedding

from app.retrieval.search.filters import build_metadata_filters


def vector_search(
    query: str,
    top_k: int = 2,
    similarity_threshold: float = 0.5,
    source: str | None = None,
    tenant_id: str | None = None,
    document_type: str | None = None,
):
    """Vector similarity search over child chunks using pgvector.

    Embeds the query and returns up to `top_k` child chunks whose cosine
    similarity meets `similarity_threshold`, optionally restricted by
    `source`, `tenant_id`, and `document_type`. Parent chunks are excluded
    because only children carry embeddings.

    Returns tuples: (id, content, source, chunk_index, parent_id, similarity).
    """

    # Generate embedding for the user's query
    query_embedding = generate_embedding(query)

    # Convert Python list into pgvector format
    query_vector = "[" + ",".join(map(str, query_embedding)) + "]"

    connection = get_connection()

    cursor = connection.cursor()

    # <=> operator is used for cosine distance in pgvector.
    # 1 - cosine distance gives us similarity score.

    conditions, filter_params = build_metadata_filters(
        source=source,
        tenant_id=tenant_id,
        document_type=document_type,
    )

    conditions.insert(0, "chunk_type = 'child'")

    conditions.append("1 - (embedding <=> %s::vector) >= %s")

    where_clause = " AND ".join(conditions)

    cursor.execute(
        f"""
        SELECT
            id,
            content,
            source,
            chunk_index,
            parent_id,
            1 - (embedding <=> %s::vector) AS similarity
        FROM document_chunks
        WHERE {where_clause}
        ORDER BY similarity DESC
        LIMIT %s
        """,
        (
            query_vector,
            *filter_params,
            query_vector,
            similarity_threshold,
            top_k,
        ),
    )

    results = cursor.fetchall()

    cursor.close()

    connection.close()

    return results


if __name__ == "__main__":

    queries = [
        "What happens when an access token expires?",
        "How should refresh tokens be stored?",
        "What happens if authentication fails?",
        "How do I cook pasta?",
    ]

    """
    For example:

        "How do I cook pasta?"

        It will still return three authentication chunks.

        That's a real RAG problem.

        Next we'll solve it with similarity thresholds:

        Similarity threshold helps us reject results
        that are not semantically relevant.
    """

    answers = []

    for query in queries:

        results = vector_search(
            query,
            similarity_threshold=0.3,
            source="data/documents/authentication.md",
        )

        answers.append((query, results))

    for query, results in answers:

        print(f"\nQuery: {query}")

        for (
            child_id,
            content,
            source,
            chunk_index,
            parent_id,
            similarity,
        ) in results:

            print(f"Similarity: {similarity}")
            print(f"Source: {source}")
            print(f"Chunk: {chunk_index}")
            print(f"Parent ID: {parent_id}")

            print(
                f"Content: {content[:50]}..."
            )  # Print first 50 characters of the content

            print("-" * 80)