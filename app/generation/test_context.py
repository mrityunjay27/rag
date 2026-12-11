from app.retrieval.search.vector_search import vector_search
from app.retrieval.parent_retrieval import fetch_parent_chunks
from app.generation.context_builder import build_context


query = "What happens when an access token expires?"

child_results = vector_search(
    query=query,
    top_k=2,
    similarity_threshold=0.3,
)

parent_results = fetch_parent_chunks(child_results)

context = build_context(parent_results)

print("QUERY:")
print(query)

print("\nPARENT CHUNKS:")

for parent_id, source, chunk_index, content in parent_results:

    print(f"\nSource: {source}")
    print(f"Parent Chunk: {chunk_index}")
    print(f"Content:\n{content}")

print("\nCONTEXT:")
print(context)
