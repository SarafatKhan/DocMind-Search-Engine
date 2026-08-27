from src.ingestion.loader import load_documents
from src.ingestion.chunker import chunk_documents

from src.embeddings.embedder import (
    load_embedding_model,
    embed_chunks
)


# Step 1: Load documents
documents = load_documents(
    "data/raw_documents"
)


# Step 2: Create chunks
chunks = chunk_documents(
    documents=documents,
    chunk_size=500,
    chunk_overlap=100
)


# Step 3: Load embedding model
model = load_embedding_model()


# Step 4: Create embeddings
embeddings = embed_chunks(
    chunks=chunks,
    model=model
)


print("\n" + "=" * 60)
print("EMBEDDING RESULTS")
print("=" * 60)

print(f"\nTotal chunks: {len(chunks)}")

print(f"Embedding shape: {embeddings.shape}")

print(f"Embedding dimension: {embeddings.shape[1]}")

print("\nFirst chunk metadata:")
print(chunks[0]["metadata"])

print("\nFirst chunk text:")
print(chunks[0]["text"][:])

print("\nFirst embedding:")
print(embeddings[0][:10])