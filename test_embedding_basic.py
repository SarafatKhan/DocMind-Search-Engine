from sentence_transformers import SentenceTransformer
import numpy as np


# Load the embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


sentences = [
    "How can I deal with errors in Python?",
    "Python uses try and except blocks for exception handling.",
    "Python can create lists with tupple are mutable collections."
]


# Convert sentences into embeddings
embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)


print("=" * 60)
print("EMBEDDING INFORMATION")
print("=" * 60)

print(f"\nNumber of sentences: {len(sentences)}")

print(f"\nEmbedding shape: {embeddings.shape}")

print(f"\nNumber of dimensions: {len(embeddings[0])}")


# Calculate similarity using dot product
similarity_0_1 = np.dot(
    embeddings[0],
    embeddings[1]
)

similarity_0_2 = np.dot(
    embeddings[0],
    embeddings[2]
)


print("\n" + "=" * 60)
print("SEMANTIC SIMILARITY")
print("=" * 60)

print(f"\nSentence 1:")
print(sentences[0])

print(f"\nSentence 2:")
print(sentences[1])

print(f"\nSimilarity: {similarity_0_1:.4f}")


print("\n" + "-" * 60)

print("\nSentence 1:")
print(sentences[0])

print(f"\nSentence 3:")
print(sentences[2])

print(f"\nSimilarity: {similarity_0_2:.4f}")