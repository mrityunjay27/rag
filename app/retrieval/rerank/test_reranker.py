from app.retrieval.search.hybrid_search import hybrid_search
from app.retrieval.rerank.reranker import rerank


query = "What happens when an access token expires?"

hybrid_results = hybrid_search(
    query=query,
    top_k=3,
)

print("\n")
print("=" * 80)
print("HYBRID SEARCH (RRF) RANKING")
print("=" * 80)

for rank, (
    result,
    rrf_score,
) in enumerate(hybrid_results, start=1):

    child_id, content, source, chunk_index, parent_id, score = result

    print(f"\nRank: {rank}")
    print(f"RRF Score: {rrf_score}")
    print(f"Source: {source}")
    print(f"Chunk: {chunk_index}")
    print(f"Parent ID: {parent_id}")
    print(f"Content:\n{content}")

reranked_results = rerank(
    query=query,
    results=hybrid_results,
    top_k=3,
)

print("\n")
print("=" * 80)
print("RERANKED RESULTS")
print("=" * 80)

for rank, (
    child_id,
    content,
    source,
    chunk_index,
    parent_id,
    score,
) in enumerate(reranked_results, start=1):

    print(f"\nRank: {rank}")
    print(f"Rerank Score: {score:.4f}")
    print(f"Source: {source}")
    print(f"Chunk: {chunk_index}")
    print(f"Parent ID: {parent_id}")
    print(f"Content:\n{content}")
