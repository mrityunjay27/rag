from app.retrieval.search.hybrid_search import hybrid_search
from app.retrieval.rerank.reranker import rerank
from app.retrieval.parent_retrieval import fetch_parent_chunks


query = "What happens when an access token expires?"

hybrid_results = hybrid_search(
    query=query,
    top_k=3,
)

reranked_results = rerank(
    query=query,
    results=hybrid_results,
    top_k=3,
)

print("\n")
print("=" * 80)
print("RERANKED CHILD CHUNKS")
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
    print(f"Child Chunk: {chunk_index}")
    print(f"Parent ID: {parent_id}")
    print(f"Content:\n{content}")

parent_results = fetch_parent_chunks(reranked_results)

print("\n")
print("=" * 80)
print("FETCHED PARENT CHUNKS")
print("=" * 80)

for rank, (
    parent_id,
    source,
    chunk_index,
    content,
) in enumerate(parent_results, start=1):

    print(f"\nParent {rank}")
    print(f"Source: {source}")
    print(f"Parent Chunk: {chunk_index}")
    print(f"Content:\n{content}")
