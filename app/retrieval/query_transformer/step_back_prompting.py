import os

from dotenv import load_dotenv
from groq import Groq

from app.retrieval.search.hybrid_search import (
    hybrid_search,
    reciprocal_rank_fusion_many,
)
from app.retrieval.rerank.reranker import rerank


# Load environment variables from .env file
load_dotenv()


client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def generate_step_back_query(query: str) -> str:
    """Generate a broader, conceptual version of `query` using Groq.

    The broader question targets the underlying principle behind the original.
    Returns a single standalone question, falling back to `query` if the model
    returns nothing.
    """

    prompt = f"""
You generate a "step-back" question for a RAG retrieval system.

Given the user's specific question, write one broader, more conceptual
question that targets the underlying principle or background knowledge.

Rules:
1. The broader question must help answer the original question.
2. Do not answer the question.
3. Return only the broader question.

User question:
{query}

Broader question:
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=0,
    )

    broader_query = response.choices[0].message.content.strip()

    return broader_query or query


def step_back_search(
    query: str,
    top_k: int = 5,
    similarity_threshold: float = 0.0,
    source: str | None = None,
    tenant_id: str | None = None,
    document_type: str | None = None,
    rerank_results: bool = True,
) -> list[tuple]:
    """Retrieve with both the original query and a generated broader query.

    Runs hybrid search for each query, fuses the two ranked lists with RRF
    (dedup by child id), then optionally reranks against the original query.
    Returns reranked `(id, content, source, chunk_index, parent_id, score)`
    tuples when `rerank_results`, otherwise `(chunk, rrf_score)` pairs.
    """

    broader_query = generate_step_back_query(query)

    original_hybrid = hybrid_search(
        query=query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        source=source,
        tenant_id=tenant_id,
        document_type=document_type,
    )

    broader_hybrid = hybrid_search(
        query=broader_query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        source=source,
        tenant_id=tenant_id,
        document_type=document_type,
    )

    ranked_lists = [
        [chunk for chunk, _ in original_hybrid],
        [chunk for chunk, _ in broader_hybrid],
    ]

    fused = reciprocal_rank_fusion_many(ranked_lists)

    if not rerank_results:
        return fused

    return rerank(
        query=query,
        results=fused,
        top_k=top_k,
    )
