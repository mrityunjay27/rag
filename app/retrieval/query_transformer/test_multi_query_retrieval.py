from app.retrieval.query_transformer.multi_query_retrieval import (
    generate_query_variations,
    multi_query_search,
)


query = "How do refresh tokens work?"


variations = generate_query_variations(
    query=query,
    num_variations=3,
)

print("\n")
print("=" * 80)
print("QUERY VARIATIONS")
print("=" * 80)

for index, variation in enumerate(variations, start=1):
    print(f"{index}. {variation}")


results = multi_query_search(
    query=query,
    top_k=3,
)

print("\n")
print("=" * 80)
print("MULTI-QUERY RERANKED RESULTS")
print("=" * 80)

for rank, (
    child_id,
    content,
    source,
    chunk_index,
    parent_id,
    score,
) in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print(f"Rerank Score: {score:.4f}")
    print(f"Source: {source}")
    print(f"Chunk: {chunk_index}")
    print(f"Parent ID: {parent_id}")
    print(f"Content:\n{content}")
