def build_context(results: list[tuple]) -> str:
    """Format parent chunks as numbered `[Source N]` blocks for the LLM prompt."""

    context_parts = []

    for index, (
        parent_id,
        source,
        chunk_index,
        content,
    ) in enumerate(results, start=1):

        context_parts.append(
            f"""
[Source {index}]
File: {source}
Parent Chunk: {chunk_index}

Content:
{content}
""".strip()
        )

    return "\n\n".join(context_parts)