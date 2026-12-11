from app.retrieval.query_transformer.query_rewriting import rewrite_query
from app.retrieval.search.hybrid_search import hybrid_search


conversation_history = """
User: How do access tokens work?
Assistant: Access tokens are short-lived JWTs sent with each request.
User: What happens when an access token expires?
Assistant: The client uses a refresh token to obtain a new access token.
"""

query = "What happens when it expires?"


def show(label: str, q: str, results: list[tuple]) -> None:
    """Print a labelled retrieval comparison for one query."""

    print("\n")
    print("=" * 80)
    print(label)
    print(f"Query: {q}")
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


rewritten = rewrite_query(
    query=query,
    conversation_history=conversation_history,
)

print("\n")
print("=" * 80)
print("QUERY REWRITING")
print("=" * 80)
print(f"Original:  {query}")
print(f"Rewritten: {rewritten}")

show(
    "ORIGINAL QUERY RETRIEVAL",
    query,
    hybrid_search(query=query, top_k=3),
)

show(
    "REWRITTEN QUERY RETRIEVAL",
    rewritten,
    hybrid_search(query=rewritten, top_k=3),
)
