
from pathlib import Path
import re


def load_documents(data_folder="data"):
    """Read all TXT documents from the data folder."""
    documents = []
    folder = Path(data_folder)

    if not folder.exists():
        raise FileNotFoundError(
            f"Data folder not found: {folder.resolve()}"
        )

    for file_path in sorted(folder.glob("*.txt")):
        content = file_path.read_text(encoding="utf-8").strip()

        if content:
            documents.append({
                "text": content,
                "source": file_path.name
            })

    if not documents:
        raise ValueError("No TXT documents found.")

    return documents


def split_into_sections(text):
    # Remove document metadata before chunking
    lines = text.splitlines()

    cleaned_lines = []
    for line in lines:
        if line.startswith("SOURCE:"):
            continue
        if line.startswith("REFERENCE:"):
            continue
        if line.startswith("TOPIC:"):
            continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines).strip()

    pattern = r"(?m)^(?=\d+\.\s+[A-Z][^\n]*$)"
    parts = re.split(pattern, text)

    sections = []

    for part in parts:
        part = part.strip()

        if part:
            sections.append(part)

    return sections


def split_long_section(section, chunk_size=1000):
    """
    Split long sections at paragraph boundaries.
    Keep code examples together whenever possible.
    """
    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", section)
        if p.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        # Keep code examples as complete blocks.
        if len(paragraph) > chunk_size and not current:
            if paragraph.startswith("Example:") or "Output:" in paragraph:
                chunks.append(paragraph)
                continue

        candidate = (
            current + "\n\n" + paragraph
            if current else paragraph
        )

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)

            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def create_chunks(documents, chunk_size=1000):
    """Create structure-aware chunks and preserve sources."""
    all_chunks = []

    for document in documents:
        sections = split_into_sections(document["text"])

        for section in sections:
            section_chunks = split_long_section(
                section,
                chunk_size
            )

            for chunk in section_chunks:
                all_chunks.append({
                    "text": chunk,
                    "source": document["source"]
                })

    return all_chunks


if __name__ == "__main__":
    documents = load_documents()
    chunks = create_chunks(documents)

    print("DOCUMENT PROCESSING SUCCESSFUL!")
    print("Number of documents:", len(documents))
    print("Number of chunks:", len(chunks))

    for i, chunk in enumerate(chunks):
        print("\n" + "=" * 60)
        print(f"CHUNK {i + 1}")
        print("Source:", chunk["source"])
        print("Length:", len(chunk["text"]))
        print("-" * 60)
        print(chunk["text"])
