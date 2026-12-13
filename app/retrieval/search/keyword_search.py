from app.db.database import get_connection

from app.retrieval.search.filters import build_metadata_filters


def keyword_search(
    query: str,
    top_k: int = 5,
    source: str | None = None,
    tenant_id: str | None = None,
    document_type: str | None = None,
):
    """Postgres full-text keyword search over child chunks.

    Matches `websearch_to_tsquery('english', query)` against the combined
    original and contextualized text
    (`COALESCE(contextualized_content, '') || ' ' || content`), ranks with
    `ts_rank_cd` over the same expression, and applies the same metadata
    filters as vector_search. Only child chunks are searched because parents
    are fetched later by id. Returns the original `content`, never the
    contextualized text.

    Returns tuples: (id, content, source, chunk_index, parent_id, score).
    """

    connection = get_connection()
    cursor = connection.cursor()

    conditions, filter_params = build_metadata_filters(
        source=source,
        tenant_id=tenant_id,
        document_type=document_type,
    )

    conditions.insert(0, "chunk_type = 'child'")

    conditions.insert(
        1,
        "to_tsvector("
        "'english', "
        "COALESCE(contextualized_content, '') || ' ' || content"
        ") @@ websearch_to_tsquery('english', %s)",
    )

    where_clause = " AND ".join(conditions)

    cursor.execute(
        f"""
        SELECT
            id,
            content,
            source,
            chunk_index,
            parent_id,
            ts_rank_cd(
                to_tsvector(
                    'english',
                    COALESCE(contextualized_content, '') || ' ' || content
                ),
                websearch_to_tsquery('english', %s)
            ) AS score
        FROM document_chunks
        WHERE {where_clause}
        ORDER BY score DESC
        LIMIT %s
        """,
        (
            query,
            query,
            *filter_params,
            top_k,
        ),
    )

    results = cursor.fetchall()

    cursor.close()
    connection.close()

    return results