import faiss
import numpy as np


def create_faiss_index(
    dimension: int
) -> faiss.Index:
    """
    Create a FAISS index for cosine similarity search.

    Since embeddings are normalized, inner product
    is equivalent to cosine similarity.
    """

    if dimension <= 0:
        raise ValueError(
            "dimension must be greater than 0."
        )

    index = faiss.IndexFlatIP(dimension)

    return index


def add_embeddings(
    index: faiss.Index,
    embeddings: np.ndarray
) -> None:
    """
    Add embeddings to the FAISS index.
    """

    if embeddings.size == 0:
        raise ValueError(
            "embeddings cannot be empty."
        )

    if embeddings.ndim != 2:
        raise ValueError(
            "embeddings must be a 2D array."
        )

    embeddings = embeddings.astype(
        np.float32
    )

    index.add(embeddings)


def search_index(
    index: faiss.Index,
    query_embedding: np.ndarray,
    top_k: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """
    Search the FAISS index using a query embedding.

    Returns:
        scores: Similarity scores
        indexes: Matching vector indexes
    """

    if index.ntotal == 0:
        raise ValueError(
            "FAISS index is empty."
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than 0."
        )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # Convert (384,) into (1, 384)
    if query_embedding.ndim == 1:
        query_embedding = np.expand_dims(
            query_embedding,
            axis=0
        )

    if query_embedding.ndim != 2:
        raise ValueError(
            "query_embedding must be a 1D or 2D array."
        )

    top_k = min(
        top_k,
        index.ntotal
    )

    scores, indexes = index.search(
        query_embedding,
        top_k
    )

    return scores, indexes