"""
Extracts text from PDFs, chunks it, and uploads it to Weaviate.
Weaviate handles embedding generation itself via the text2vec-openai module,
so we never call an embedding API directly from this code.
"""

import os
import sys
from pathlib import Path

import weaviate
from weaviate.classes.config import Configure, DataType, Property
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

COLLECTION_NAME = "DocumentChunk"
CHUNK_SIZE = 500      # words per chunk
CHUNK_OVERLAP = 50    # words shared between consecutive chunks


def get_client():
    """Connect to a local Weaviate instance (see docker-compose.yml)."""
    return weaviate.connect_to_local(
        headers={"X-OpenAI-Api-Key": os.environ.get("OPENAI_API_KEY", "")}
    )


def ensure_collection(client):
    """Create the DocumentChunk collection if it doesn't already exist."""
    if client.collections.exists(COLLECTION_NAME):
        return client.collections.get(COLLECTION_NAME)

    return client.collections.create(
        name=COLLECTION_NAME,
        vector_config=Configure.Vectors.text2vec_openai(),
        generative_config=Configure.Generative.openai(),
        properties=[
            Property(name="content", data_type=DataType.TEXT),
            Property(name="source", data_type=DataType.TEXT),
            Property(name="page", data_type=DataType.INT),
            Property(name="chunk_index", data_type=DataType.INT),
        ],
    )


def extract_pages(pdf_path):
    """Yield (page_number, page_text) for each non-empty page in a PDF."""
    reader = PdfReader(pdf_path)
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            yield page_num, text


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping word-based chunks."""
    words = text.split()
    if not words:
        return
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(words), step):
        piece = words[start:start + chunk_size]
        if piece:
            yield " ".join(piece)
        if start + chunk_size >= len(words):
            break


def ingest_pdf(client, pdf_path):
    """Extract, chunk, and upload a single PDF. Returns number of chunks indexed."""
    collection = ensure_collection(client)
    source_name = Path(pdf_path).name
    count = 0

    with collection.batch.dynamic() as batch:
        for page_num, page_text in extract_pages(pdf_path):
            for i, chunk in enumerate(chunk_text(page_text)):
                batch.add_object(properties={
                    "content": chunk,
                    "source": source_name,
                    "page": page_num,
                    "chunk_index": i,
                })
                count += 1

    failed = collection.batch.failed_objects
    if failed:
        print(f"Warning: {len(failed)} chunks failed to import for {source_name}")

    return count


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py file1.pdf [file2.pdf ...]")
        sys.exit(1)

    client = get_client()
    try:
        for path in sys.argv[1:]:
            n = ingest_pdf(client, path)
            print(f"Ingested {n} chunks from {path}")
    finally:
        client.close()