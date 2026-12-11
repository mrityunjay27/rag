import os
import re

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


def _clean_variations(
    text: str,
    original: str,
    num_variations: int,
) -> list[str]:
    """Parse LLM output into unique query variations, excluding the original."""

    variations = []
    seen = {original.strip().lower()}

    for line in text.splitlines():

        line = re.sub(r"^\s*(?:\d+[\.\)]|[-*])\s*", "", line).strip()

        if not line:
            continue

        key = line.lower()

        if key in seen:
            continue

        seen.add(key)
        variations.append(line)

        if len(variations) >= num_variations:
            break

    return variations


def generate_query_variations(
    query: str,
    num_variations: int = 3,
) -> list[str]:
    """Generate alternative phrasings of `query` using Groq.

    Returns a list that always starts with the original query, followed by up
    to `num_variations` unique variations. Falls back to `[query]` if the model
    returns nothing usable.
    """

    prompt = f"""
You generate search query variations for a RAG retrieval system.

Given the user's question, write {num_variations} different search queries
that express the same information need.

Rules:
1. Each variation must keep the user's original intent.
2. Use different wording, synonyms, or emphasis.
3. Do not answer the question.
4. Return only the queries, one per line, without numbering.

User question:
{query}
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

    text = response.choices[0].message.content

    variations = _clean_variations(
        text=text,
        original=query,
        num_variations=num_variations,
    )

    return [query, *variations]


def multi_query_search(
    query: str,
    top_k: int = 5,
    similarity_threshold: float = 0.0,
    source: str | None = None,
    tenant_id: str | None = None,
    document_type: str | None = None,
    num_variations: int = 3,
    rerank_results: bool = True,
) -> list[tuple]:
    """Retrieve with the original query plus LLM-generated variations.

    Runs hybrid search for each query, fuses all ranked lists with multi-list
    RRF (dedup by child id), then optionally reranks against the original
    query. Returns reranked `(id, content, source, chunk_index, parent_id,
    score)` tuples when `rerank_results`, otherwise `(chunk, rrf_score)` pairs.
    """

    queries = generate_query_variations(
        query=query,
        num_variations=num_variations,
    )

    ranked_lists = []

    for variation in queries:

        hybrid_results = hybrid_search(
            query=variation,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            source=source,
            tenant_id=tenant_id,
            document_type=document_type,
        )

        ranked_lists.append(
            [chunk for chunk, _ in hybrid_results]
        )

    fused = reciprocal_rank_fusion_many(ranked_lists)

    if not rerank_results:
        return fused

    return rerank(
        query=query,
        results=fused,
        top_k=top_k,
    )
