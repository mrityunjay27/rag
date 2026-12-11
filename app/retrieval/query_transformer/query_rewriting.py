import os

from dotenv import load_dotenv
from groq import Groq


# Load environment variables from .env file
load_dotenv()


client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def rewrite_query(
    query: str,
    conversation_history: str | None = None,
) -> str:
    """Rewrite a user query into a clear, standalone retrieval query.

    Uses Groq to resolve ambiguity (e.g. pronouns like "it") from
    `conversation_history` when available, while preserving the user's intent.
    Returns only the rewritten query text, never an answer.
    """

    history_block = ""

    if conversation_history:
        history_block = f"""
Conversation history:
{conversation_history}
"""

    prompt = f"""
You are a query rewriter for a RAG retrieval system.

Rewrite the user's question into a single, clear, standalone search query.

Rules:
1. Resolve ambiguous references (such as "it", "they", "this") using the
   conversation history when it is available.
2. Preserve the user's original intent.
3. Do not answer the question.
4. Do not add explanations.
5. Return only the rewritten query.
{history_block}
User question:
{query}

Rewritten query:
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

    return response.choices[0].message.content.strip()
