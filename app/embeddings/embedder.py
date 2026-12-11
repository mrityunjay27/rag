from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"     # Vector dimensions: 384

model = SentenceTransformer(MODEL_NAME)


def generate_embedding(text: str) -> list[float]:
    """Encode `text` into a 384-dimensional embedding with all-MiniLM-L6-v2."""

    embedding = model.encode(text)
    return embedding.tolist()