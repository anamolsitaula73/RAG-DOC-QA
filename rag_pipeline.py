"""
rag_pipeline.py
Core retrieval-augmented generation logic:
  1. Embed the user's question
  2. Retrieve the top-k most relevant chunks from Chroma
  3. If nothing is relevant enough (similarity threshold), refuse to guess
  4. Otherwise, ask the LLM to answer using ONLY the retrieved context
  5. Return the answer plus the exact source documents/pages used
"""

import os
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

DB_DIR = "chroma_db"
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

TOP_K = 5
# Chroma returns L2 distance by default (lower = more similar).
# This threshold was chosen empirically for text-embedding-3-small;
# tune it after testing against your own documents if needed.
DISTANCE_THRESHOLD = 0.9

SYSTEM_PROMPT = """You are a document Q&A assistant. You must answer questions
using ONLY the context provided below, which was retrieved from the user's own
documents. Do not use any outside knowledge and do not guess.

Rules:
- If the answer is fully or partially contained in the context, answer clearly
  and concisely based only on that context.
- If the context does not contain enough information to answer, respond exactly:
  "I couldn't find an answer to that in the provided documents."
- Never fabricate facts, numbers, or details not present in the context.
- Keep answers concise and directly responsive to the question.
"""


class RAGPipeline:
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY not found. Copy .env.example to .env and add your key."
            )
        self.client = OpenAI(api_key=api_key)
        chroma_client = chromadb.PersistentClient(path=DB_DIR)
        try:
            self.collection = chroma_client.get_collection(COLLECTION_NAME)
        except Exception:
            self.collection = None  # ingestion hasn't been run yet

    def is_ready(self) -> bool:
        return self.collection is not None and self.collection.count() > 0

    def _embed_query(self, query: str):
        response = self.client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
        return response.data[0].embedding

    def retrieve(self, query: str, top_k: int = TOP_K):
        query_embedding = self._embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        chunks = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        retrieved = [
            {"text": c, "source": m["source"], "page": m["page"], "distance": d}
            for c, m, d in zip(chunks, metadatas, distances)
        ]
        return retrieved

    def answer(self, question: str):
        if not self.is_ready():
            return {
                "answer": "No documents have been ingested yet. Run ingest.py first.",
                "sources": [],
                "grounded": False,
            }

        retrieved = self.retrieve(question)

        # Filter out chunks that aren't similar enough to be trustworthy context.
        relevant = [r for r in retrieved if r["distance"] <= DISTANCE_THRESHOLD]

        if not relevant:
            return {
                "answer": "I couldn't find an answer to that in the provided documents.",
                "sources": [],
                "grounded": False,
            }

        context_blocks = []
        for r in relevant:
            context_blocks.append(
                f"[Source: {r['source']}, page {r['page']}]\n{r['text']}"
            )
        context = "\n\n---\n\n".join(context_blocks)

        user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

        response = self.client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,  # deterministic, grounded answers over creative ones
        )

        answer_text = response.choices[0].message.content

        # De-duplicate sources for a clean citation list (same doc/page may
        # appear from multiple chunks).
        seen = set()
        sources = []
        for r in relevant:
            key = (r["source"], r["page"])
            if key not in seen:
                seen.add(key)
                sources.append({"document": r["source"], "page": r["page"]})

        fallback_phrase = "i couldn't find an answer to that in the provided documents"
        grounded = fallback_phrase not in answer_text.strip().lower()

        return {
            "answer": answer_text,
            "sources": sources if grounded else [],
            "grounded": grounded,
        }
