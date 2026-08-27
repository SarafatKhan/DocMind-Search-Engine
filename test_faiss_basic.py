import faiss
import numpy as np


# Three simple normalized vectors
vectors = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.8, 0.2, 0.0]
], dtype=np.float32)


# Create FAISS index
dimension = vectors.shape[1]

index = faiss.IndexFlatIP(dimension)


# Add vectors to index
index.add(vectors)


print("Number of vectors in index:")
print(index.ntotal)


# Create a query vector
query = np.array(
    [[0.9, 0.1, 0.0]],
    dtype=np.float32
)


# Search for top 2 vectors
scores, indexes = index.search(
    query,
    k=2
)


print("\nSimilarity scores:")
print(scores)

print("\nMatching indexes:")
print(indexes)