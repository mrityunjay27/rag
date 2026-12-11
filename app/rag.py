import re

from app.retrieval.query_transformer.query_rewriting import rewrite_query
from app.retrieval.search.hybrid_search import hybrid_search
from app.retrieval.rerank.reranker import rerank
from app.retrieval.parent_retrieval import fetch_parent_chunks
from app.generation.context_builder import build_context
from app.generation.generator import generate_answer


def resolve_citations(
    answer: str,
    results: list[tuple],
) -> str:
    """Append a Sources section for each `[Source N]` citation in `answer`."""

    # The LLM can emit Unicode spaces (e.g. U+202F) and full-width brackets
    # inside citations, so normalize them before matching.
    answer = re.sub(r"[^\S\n]+", " ", answer)
    answer = answer.replace("【", "[").replace("】", "]")

    sources = []

    for index, (
        parent_id,
        source,
        chunk_index,
        content,
    ) in enumerate(results, start=1):

        citation = f"[Source {index}]"

        if citation in answer:

            source_info = (
                f"{citation} {source} — Parent Chunk {chunk_index}"
            )

            sources.append(source_info)

    if sources:

        answer += "\n\nSources:\n"
        answer += "\n".join(sources)

    return answer


def ask(
    query: str,
    top_k: int = 2,
    similarity_threshold: float = 0.3,
    source: str | None = None,
    tenant_id: str | None = None,
    document_type: str | None = None,
    conversation_history: str | None = None,
):
    """Run the full RAG pipeline: rewrite → child retrieval → rerank → parents
    → context → generate.

    The query is rewritten for retrieval (resolving ambiguity from
    `conversation_history`), while the original `query` is used for generation.
    Hybrid search and reranking operate on embedded child chunks; the parent
    chunks of the winning children are then fetched to build a wider context.
    `source`, `tenant_id`, and `document_type` restrict both child retrieval
    and parent fetching. Returns the generated answer with citations resolved
    to parent file and chunk metadata.
    """

    print("\n")
    print("=" * 80)
    print("QUESTION")
    print("=" * 80)

    print(query)

    # Rewrite the query into a clear, standalone form for retrieval only.
    retrieval_query = rewrite_query(
        query=query,
        conversation_history=conversation_history,
    )

    if not retrieval_query:
        retrieval_query = query

    print("\n")
    print("=" * 80)
    print("REWRITTEN QUERY (used for retrieval)")
    print("=" * 80)

    print(retrieval_query)

    # tenant_id must come from authenticated server-side identity in production,
    # never from an untrusted request parameter.
    hybrid_results = hybrid_search(
        query=retrieval_query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        source=source,
        tenant_id=tenant_id,
        document_type=document_type,
    )

    # Re-rank the candidates with a cross-encoder before building context
    results = rerank(
        query=retrieval_query,
        results=hybrid_results,
        top_k=top_k,
    )

    # --- Optional advanced retrieval strategies (disabled) -------------------
    # These helpers run their own retrieval AND reranking, so they replace the
    # hybrid_search + rerank block above. Uncomment one of them to try it.
    #
    # from app.retrieval.query_transformer.multi_query_retrieval import multi_query_search
    #
    # results = multi_query_search(
    #     query=retrieval_query,
    #     top_k=top_k,
    #     similarity_threshold=similarity_threshold,
    #     source=source,
    #     tenant_id=tenant_id,
    #     document_type=document_type,
    # )
    #
    # from app.retrieval.query_transformer.step_back_prompting import step_back_search
    #
    # results = step_back_search(
    #     query=retrieval_query,
    #     top_k=top_k,
    #     similarity_threshold=similarity_threshold,
    #     source=source,
    #     tenant_id=tenant_id,
    #     document_type=document_type,
    # )
    # -------------------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("RETRIEVED CHILD CHUNKS")
    print("=" * 80)

    if results:

        for index, (
            child_id,
            content,
            result_source,
            chunk_index,
            parent_id,
            score,
        ) in enumerate(results, start=1):

            print(f"\nChunk {index}")
            print(f"Rerank Score: {score:.4f}")
            print(f"Source: {result_source}")
            print(f"Child Index: {chunk_index}")
            print(f"Parent ID: {parent_id}")
            print(f"Content:\n{content}")

    else:

        print("No relevant chunks found.")

        print("\n")
        print("=" * 80)
        print("FINAL ANSWER")
        print("=" * 80)

        print("I don't know based on the provided context.")

        return "I don't know based on the provided context."

    # Fetch the parent sections of the winning children for wider context.
    parent_results = fetch_parent_chunks(
        reranked_results=results,
        source=source,
        tenant_id=tenant_id,
        document_type=document_type,
    )

    print("\n")
    print("=" * 80)
    print("FETCHED PARENT CHUNKS")
    print("=" * 80)

    if parent_results:

        for index, (
            parent_id,
            result_source,
            chunk_index,
            content,
        ) in enumerate(parent_results, start=1):

            print(f"\nParent {index}")
            print(f"Source: {result_source}")
            print(f"Parent Chunk: {chunk_index}")
            print(f"Content:\n{content}")

    else:

        print("No parent chunks found.")
        return "I don't know based on the provided context."

    # Build context from the parent chunks
    context = build_context(parent_results)

    print("\n")
    print("=" * 80)
    print("CONTEXT SENT TO LLM")
    print("=" * 80)

    print(context)

    # Generate an answer using the retrieved context
    answer = generate_answer(
        query=query,
        context=context,
    )

    # Resolve LLM citation references to actual source metadata
    answer = resolve_citations(
        answer=answer,
        results=parent_results,
    )

    print("\n")
    print("=" * 80)
    print("FINAL ANSWER")
    print("=" * 80)

    print(answer)

    return answer