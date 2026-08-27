from pathlib import Path
import pymupdf


def load_pdf(file_path: str) -> list[dict]:
    """
    Load a PDF file and extract text page by page.

    Args:
        file_path: Path to the PDF file.

    Returns:
        A list of dictionaries containing:
        - text
        - metadata (source filename and page number)
    """

    documents = []

    try:
        pdf = pymupdf.open(file_path)

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text().strip()

            # Skip pages that contain no extractable text
            if not text:
                continue

            document = {
                "text": text,
                "metadata": {
                    "source": Path(file_path).name,
                    "page": page_number
                }
            }

            documents.append(document)

        pdf.close()

    except Exception as error:
        print(f"Error loading PDF '{file_path}': {error}")

    return documents


def load_documents(folder_path: str) -> list[dict]:
    """
    Load all PDF files from a folder.

    Args:
        folder_path: Path to the folder containing PDFs.

    Returns:
        A list containing documents from all PDFs.
    """

    all_documents = []

    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {folder_path}"
        )

    pdf_files = list(folder.glob("*.pdf")) + list(folder.glob("*.docx"))

    if not pdf_files:
        print("No PDF files found.")
        return all_documents

    for pdf_file in pdf_files:

        print(f"Loading: {pdf_file.name}")

        documents = load_pdf(pdf_file)

        all_documents.extend(documents)

    print(
        f"\nSuccessfully loaded {len(all_documents)} pages."
    )

    return all_documents