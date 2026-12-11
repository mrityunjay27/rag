# Too Naive. CHUNK SIZE is not considered. Just splits by paragraphs.
def chunk_text_v1(text: str) -> list[str]:
    """Take a string and return a list of paragraphs as chunks.
    Paragraph based chunker.
    """
    paragraphs = text.split("\n\n")

    chunks = []

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if paragraph:
            chunks.append(paragraph)

    return chunks

# A more sophisticated chunker that considers chunk size and overlap.
# Production RAG chunking are token aware, not character based.
def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    """Split `text` into paragraph-aware chunks of ~`chunk_size` chars with `overlap`."""

    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:

        if len(current_chunk) + len(paragraph) <= chunk_size:
            current_chunk += paragraph + "\n\n"

        else:
            if current_chunk:
                chunks.append(current_chunk.strip())

            overlap_text = current_chunk[-overlap:]

            current_chunk = overlap_text + "\n\n" + paragraph

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def _split_child_chunks(
    text: str,
    child_size: int,
) -> list[str]:
    """Split `text` into word-based chunks of roughly `child_size` words."""

    words = text.split()

    return [
        " ".join(words[start:start + child_size])
        for start in range(0, len(words), child_size)
        if words[start:start + child_size]
    ]


def create_parent_child_chunks(
    text: str,
    parent_size: int = 500,
    child_size: int = 100,
) -> list[dict]:
    """Split `text` into parent sections and their child chunks.

    Parent sections group consecutive paragraphs until adding another
    paragraph would exceed `parent_size` words. Each parent is then split into
    word-based child chunks of roughly `child_size` words. Only children are
    embedded later; parents provide the wider context at generation time.

    Returns a list of `{"parent": str, "children": [str, ...]}` dicts.
    """

    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]

    parent_chunks = []
    current_parent = []
    current_word_count = 0

    for paragraph in paragraphs:

        word_count = len(paragraph.split())

        if current_word_count + word_count > parent_size and current_parent:
            parent_chunks.append("\n\n".join(current_parent))
            current_parent = []
            current_word_count = 0

        current_parent.append(paragraph)
        current_word_count += word_count

    if current_parent:
        parent_chunks.append("\n\n".join(current_parent))

    results = []

    for parent in parent_chunks:

        results.append(
            {
                "parent": parent,
                "children": _split_child_chunks(parent, child_size),
            }
        )

    return results

