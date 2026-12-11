from app.db.database import get_connection

from app.retrieval.filters import build_metadata_filters


def keyword_search(
    query: str,
    top_k: int = 5,
    source: str | None = None,
    tenant_id: str | None = None,
    document_type: str | None = None,
):

    connection = get_connection()
    cursor = connection.cursor()

    conditions, filter_params = build_metadata_filters(
        source=source,
        tenant_id=tenant_id,
        document_type=document_type,
    )

    conditions.insert(
        0,
        "to_tsvector('english', content) @@ websearch_to_tsquery('english', %s)",
    )

    where_clause = " AND ".join(conditions)

    cursor.execute(
        f"""
        SELECT
            content,
            source,
            chunk_index,
            ts_rank_cd(
                to_tsvector('english', content),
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