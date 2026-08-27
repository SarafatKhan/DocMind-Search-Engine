from src.ingestion.loader import load_documents
from src.ingestion.chunker import chunk_documents


# Step 1: Load PDF documents
documents = load_documents(
    "data/raw_documents"
)


# Step 2: Convert documents into chunks
chunks = chunk_documents(
    documents=documents,
    chunk_size=500,
    chunk_overlap=100
)


# Step 3: Print information
print("\n" + "=" * 60)

print(f"Total pages loaded: {len(documents)}")
print(f"Total chunks created: {len(chunks)}")

print("=" * 60)


# Step 4: Print first 3 chunks
for i, chunk in enumerate(chunks[:3]):

    print(f"\nCHUNK {i}")

    print("-" * 60)

    print("Metadata:")
    print(chunk["metadata"])

    print("\nText:")
    print(chunk["text"])

    print("\nLength:")
    print(len(chunk["text"]))

    print("=" * 60)