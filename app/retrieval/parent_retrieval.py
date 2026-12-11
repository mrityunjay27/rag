from app.db.database import get_connection

from app.retrieval.search.filters import build_metadata_filters


def fetch_parent_chunks(
    reranked_results: list[tuple],
    source: str | None = None,
    tenant_id: str | None = None,
    document_type: str | None = None,
) -> list[tuple]:
    """Fetch parent chunks for the parents of reranked child results.

    Child results are `(id, content, source, chunk_index, parent_id,
    rerank_score)` tuples. Parent ids are deduplicated in reranker order, so
    the most relevant parent sections come first. `source`, `tenant_id`, and
    `document_type` are re-applied so parent fetches respect the same
    permissions as child retrieval.

    Returns tuples: (id, source, chunk_index, content).
    """

    parent_ids = list(
        dict.fromkeys(
            result[4]
            for result in reranked_results
            if result[4] is not None
        )
    )

    if not parent_ids:
        return []

    metadata_conditions, filter_params = build_metadata_filters(
        source=source,
        tenant_id=tenant_id,
        document_type=document_type,
    )

    conditions = [
        "id = ANY(%s::uuid[])",
        "chunk_type = 'parent'",
        *metadata_conditions,
    ]

    where_clause = " AND ".join(conditions)

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        f"""
        SELECT
            id,
            source,
            chunk_index,
            content
        FROM document_chunks
        WHERE {where_clause}
        """,
        (
            parent_ids,
            *filter_params,
        ),
    )

    rows = cursor.fetchall()

    cursor.close()
    connection.close()

    parents_by_id = {
        row[0]: row
        for row in rows
    }

    return [
        parents_by_id[parent_id]
        for parent_id in parent_ids
        if parent_id in parents_by_id
    ]
