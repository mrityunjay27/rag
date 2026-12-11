from app.retrieval.search.hybrid_search import hybrid_search


query = "What happens when an access token expires?"


def show(label: str, results: list[tuple]) -> None:
    """Print a labelled list of hybrid search results."""

    print("\n")
    print("=" * 80)
    print(label)
    print("=" * 80)

    if not results:
        print("No chunks returned.")
        return

    for rank, (result, rrf_score) in enumerate(results, start=1):

        child_id, content, source, chunk_index, parent_id, score = result

        print(f"\nRank: {rank}")
        print(f"RRF Score: {rrf_score}")
        print(f"Source: {source}")
        print(f"Chunk: {chunk_index}")
        print(f"Parent ID: {parent_id}")
        print(f"Content:\n{content}")


show(
    "UNFILTERED",
    hybrid_search(query=query, top_k=3),
)

show(
    "FILTERED: source = data/documents/authentication.md",
    hybrid_search(
        query=query,
        top_k=3,
        source="data/documents/authentication.md",
    ),
)

show(
    "FILTERED: source = data/documents/billing.md (no match)",
    hybrid_search(
        query=query,
        top_k=3,
        source="data/documents/billing.md",
    ),
)
