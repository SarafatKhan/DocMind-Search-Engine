from sentence_transformers import SentenceTransformer
import numpy as np


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(
    model_name: str = DEFAULT_MODEL
) -> SentenceTransformer:
    """
    Load and return the embedding model.
    """

    print(f"Loading embedding model: {model_name}")

    model = SentenceTransformer(model_name)

    print("Embedding model loaded successfully.")

    return model


def embed_texts(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int = 32
) -> np.ndarray:
    """
    Convert a list of text strings into normalized embeddings.
    """

    if not texts:
        raise ValueError(
            "texts cannot be empty."
        )

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    return embeddings


def embed_chunks(
    chunks: list[dict],
    model: SentenceTransformer,
    batch_size: int = 32
) -> np.ndarray:
    """
    Extract text from chunks and convert it into embeddings.
    """

    if not chunks:
        raise ValueError(
            "chunks cannot be empty."
        )

    texts = []

    for chunk in chunks:

        text = chunk.get("text", "").strip()

        if not text:
            raise ValueError(
                "A chunk contains empty text."
            )

        texts.append(text)

    embeddings = embed_texts(
        texts=texts,
        model=model,
        batch_size=batch_size
    )

    return embeddings