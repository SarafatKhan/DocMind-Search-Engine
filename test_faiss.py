from src.ingestion.loader import load_documents
from src.ingestion.chunker import chunk_documents

from src.embeddings.embedder import (
    load_embedding_model,
    embed_chunks,
    embed_texts
)

from src.retrieval.faiss_store import (
    create_faiss_index,
    add_embeddings,
    search_index
)


# ============================================
# STEP 1: LOAD DOCUMENTS
# ============================================

documents = load_documents(
    "data/raw_documents"
)


# ============================================
# STEP 2: CREATE CHUNKS
# ============================================

chunks = chunk_documents(
    documents=documents,
    chunk_size=500,
    chunk_overlap=50
)


# ============================================
# STEP 3: LOAD EMBEDDING MODEL
# ============================================

model = load_embedding_model()


# ============================================
# STEP 4: CREATE DOCUMENT EMBEDDINGS
# ============================================

embeddings = embed_chunks(
    chunks=chunks,
    model=model
)


# ============================================
# STEP 5: CREATE FAISS INDEX
# ============================================

dimension = embeddings.shape[1]

index = create_faiss_index(
    dimension=dimension
)


# ============================================
# STEP 6: ADD EMBEDDINGS
# ============================================

add_embeddings(
    index=index,
    embeddings=embeddings
)


print("\n" + "=" * 60)
print("FAISS INDEX INFORMATION")
print("=" * 60)

print(f"\nTotal vectors in FAISS: {index.ntotal}")
print(f"Vector dimension: {dimension}")


# ============================================
# STEP 7: CREATE QUERY
# ============================================

queries = ["What is object-oriented programming?",
            "How to handle errors in python"
]


# ============================================
# STEP 8: EMBED QUERY
# ============================================

query_embedding = embed_texts(
    texts=queries,
    model=model
)


# ============================================
# STEP 9: SEARCH FAISS
# ============================================

scores, indexes = search_index(
    index=index,
    query_embedding=query_embedding,
    top_k=3
)


# ============================================
# STEP 10: DISPLAY RESULTS
# ============================================

print("\n" + "=" * 60)
print("SEARCH RESULTS")
print("=" * 60)



for query, query_scores, query_indexes in zip(
    queries,
    scores,
    indexes
):

    print(f"\nQuery: {query}\n")

    for rank, (score, chunk_index) in enumerate(
        zip(query_scores, query_indexes),
        start=1
    ):

        chunk = chunks[chunk_index]

        print(f"Result {rank}")

        print(f"Similarity Score: {score:.4f}")

        print(
            f"Source: "
            f"{chunk['metadata']['source']}"
        )

        print(
            f"Page: "
            f"{chunk['metadata']['page']}"
        )

        print("\nText:")

        print(chunk["text"])

        print("\n" + "-" * 60)