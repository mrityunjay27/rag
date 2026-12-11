def build_metadata_filters(
    source: str | None = None,
    tenant_id: str | None = None,
    document_type: str | None = None,
) -> tuple[list[str], list]:
    """Return SQL conditions and their params for the requested metadata filters."""

    conditions = []
    params = []

    if source is not None:
        conditions.append("source = %s")
        params.append(source)

    if tenant_id is not None:
        conditions.append("tenant_id = %s")
        params.append(tenant_id)

    if document_type is not None:
        conditions.append("document_type = %s")
        params.append(document_type)

    return conditions, params
