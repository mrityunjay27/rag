import os

from dotenv import load_dotenv
from groq import Groq


# Load environment variables from .env file
load_dotenv()


client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def contextualize_chunk(
    parent_content: str,
    child_content: str,
) -> str:
    """Write 1-3 sentences situating `child_content` within `parent_content`.

    Uses Groq to explain the topic, entity, or section needed to understand the
    child chunk on its own, resolving references only when the parent makes
    their meaning clear. Returns the generated context. Raises `ValueError` if
    the model returns an empty description so ingestion never embeds an
    incomplete contextualized chunk.
    """

    prompt = f"""
You are helping prepare document chunks for a RAG system.

Given the parent section and a child chunk, write 1-3 sentences explaining
the context needed to understand the child chunk independently.

Rules:
1. Use only information from the parent section.
2. Do not add facts that are not present in the document.
3. Identify the relevant topic, entity, or section.
4. Resolve references such as "it", "they", or "this" when the parent
   section makes their meaning clear.
5. Keep the context concise.
6. Do not repeat or rewrite the child chunk.

Parent section:
{parent_content}

Child chunk:
{child_content}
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

    context = response.choices[0].message.content.strip()

    if not context:
        raise ValueError(
            "Contextualization returned empty content."
        )

    return context
