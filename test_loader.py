from src.ingestion.loader import load_documents


documents = load_documents(
    "data/raw_documents"
)


print("\nTotal documents:", len(documents))


if documents:

    print("\6th document:\n")

    print("Source:",
          documents[5]["metadata"]["source"])

    print("Page:",
          documents[5]["metadata"]["page"])

    print("\nText Preview:\n")

    print(documents[5]["text"][:1000])