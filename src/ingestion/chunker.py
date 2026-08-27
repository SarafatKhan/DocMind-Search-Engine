from copy import deepcopy


def validate_chunk_parameters(
    chunk_size: int,
    chunk_overlap: int
) -> None:
    """
    Validate chunking parameters.
    """

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than 0."
        )

    if chunk_overlap < 0:
        raise ValueError(
            "chunk_overlap cannot be negative."
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )


def split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int
) -> list[str]:
    """
    Split text into overlapping chunks.

    The chunker tries to avoid cutting words by
    ending chunks at whitespace when possible.
    """

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(
            start + chunk_size,
            text_length
        )

        # If this is not the last part of the text,
        # try to end at whitespace instead of
        # cutting a word in the middle.
        if end < text_length:

            last_space = text.rfind(
                " ",
                start,
                end
            )

            if last_space > start:
                end = last_space

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Stop if we reached the end of the text
        if end >= text_length:
            break

        # Move forward while keeping overlap
        next_start = end - chunk_overlap

        next_space = text.find(
            " ",
            next_start,
            end
        )

        if next_space != -1:
            start = next_space + 1
        else:
            start = next_start

    return chunks


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> list[dict]:
    """
    Split loaded documents into smaller chunks.

    Each chunk preserves the original metadata
    and receives a unique chunk_id.

    Args:
        documents: Output from loader.py
        chunk_size: Maximum characters per chunk
        chunk_overlap: Number of overlapping characters

    Returns:
        A list of chunk dictionaries.
    """

    validate_chunk_parameters(
        chunk_size,
        chunk_overlap
    )

    all_chunks = []

    chunk_id = 0

    for document in documents:

        text = document.get("text", "")

        if not text.strip():
            continue

        text_chunks = split_text(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for chunk_text in text_chunks:

            metadata = deepcopy(
                document.get("metadata", {})
            )

            metadata["chunk_id"] = chunk_id

            chunk = {
                "text": chunk_text,
                "metadata": metadata
            }

            all_chunks.append(chunk)

            chunk_id += 1

    return all_chunks