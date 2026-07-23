"""
ingest.py
Reads all PDFs from the docs/ folder, splits them into overlapping chunks,
embeds them with OpenAI, and stores them in a local Chroma vector database
along with source metadata (filename + page number) for citations.

Run this once whenever you add/change documents in docs/:
    python ingest.py
"""

import os
import glob
from pypdf import PdfReader
from openai import OpenAI
import chromadb
from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = "docs"
DB_DIR = "chroma_db"
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "text-embedding-3-small"

# Chunking parameters
CHUNK_SIZE = 800       # approx characters per chunk
CHUNK_OVERLAP = 150    # overlap between chunks to preserve context across boundaries


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Split text into overlapping chunks by character count."""
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def load_pdf_chunks(filepath: str):
    """Extract text page-by-page from a PDF and return a list of
    (chunk_text, page_number) tuples so we can cite exact pages later."""
    reader = PdfReader(filepath)
    results = []
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if not page_text.strip():
            continue
        for chunk in chunk_text(page_text):
            results.append((chunk, page_num))
    return results


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY not found. Copy .env.example to .env and add your key."
        )

    client = OpenAI(api_key=api_key)

    pdf_paths = glob.glob(os.path.join(DOCS_DIR, "*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in ./{DOCS_DIR}/. Add your documents there and re-run.")
        return

    print(f"Found {len(pdf_paths)} PDF(s). Starting ingestion...")

    chroma_client = chromadb.PersistentClient(path=DB_DIR)
    # Fresh start each time you re-ingest, to avoid stale/duplicate chunks
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma_client.create_collection(name=COLLECTION_NAME)

    all_chunks = []
    all_metadatas = []
    all_ids = []

    for pdf_path in pdf_paths:
        filename = os.path.basename(pdf_path)
        print(f"  Reading {filename} ...")
        page_chunks = load_pdf_chunks(pdf_path)
        for i, (chunk, page_num) in enumerate(page_chunks):
            all_chunks.append(chunk)
            all_metadatas.append({"source": filename, "page": page_num})
            all_ids.append(f"{filename}-p{page_num}-c{i}")
        print(f"    -> {len(page_chunks)} chunk(s) extracted")

    if not all_chunks:
        print("No extractable text found in any PDF (are they scanned/image-only?).")
        return

    print(f"Embedding {len(all_chunks)} chunks with {EMBEDDING_MODEL} ...")

    # Batch embeddings to stay well under API request limits
    batch_size = 100
    for start in range(0, len(all_chunks), batch_size):
        end = start + batch_size
        batch_texts = all_chunks[start:end]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch_texts)
        embeddings = [item.embedding for item in response.data]

        collection.add(
            ids=all_ids[start:end],
            documents=batch_texts,
            metadatas=all_metadatas[start:end],
            embeddings=embeddings,
        )
        print(f"  Indexed {end if end < len(all_chunks) else len(all_chunks)}/{len(all_chunks)}")

    print(f"\nDone. Vector store saved to ./{DB_DIR}/")
    print("You can now run: streamlit run app.py")


if __name__ == "__main__":
    main()
