from app.retrieval.query_transformer.step_back_prompting import (
    generate_step_back_query,
    step_back_search,
)


query = "Why does my refresh token become invalid?"


broader_query = generate_step_back_query(query=query)

print("\n")
print("=" * 80)
print("STEP-BACK QUERY")
print("=" * 80)
print(f"Original: {query}")
print(f"Broader:  {broader_query}")


results = step_back_search(
    query=query,
    top_k=3,
)

print("\n")
print("=" * 80)
print("STEP-BACK RERANKED RESULTS")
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
