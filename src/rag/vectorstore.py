"""Chroma-backed vector store with local sentence-transformers embeddings."""
import hashlib
from typing import Dict, List

import chromadb


class VectorStore:
    def __init__(self, persist_dir: str, embedding_model: str):
        from sentence_transformers import SentenceTransformer

        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="documents", metadata={"hnsw:space": "cosine"}
        )
        self.model = SentenceTransformer(embedding_model)

    def _embed(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def add_chunks(self, chunks: List[str], metadatas: List[Dict]) -> int:
        if not chunks:
            return 0
        ids = [
            hashlib.sha1(f"{m['source']}|{m['page']}|{i}|{c}".encode()).hexdigest()
            for i, (c, m) in enumerate(zip(chunks, metadatas))
        ]
        self.collection.upsert(
            ids=ids, documents=chunks, metadatas=metadatas, embeddings=self._embed(chunks)
        )
        return len(chunks)

    def query(self, question: str, top_k: int = 4) -> List[Dict]:
        if self.collection.count() == 0:
            return []
        res = self.collection.query(
            query_embeddings=self._embed([question]),
            n_results=min(top_k, self.collection.count()),
        )
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({"text": doc, "source": meta["source"], "page": meta["page"],
                         "score": round(1 - dist, 3)})
        return hits

    def list_sources(self) -> List[str]:
        data = self.collection.get(include=["metadatas"])
        return sorted({m["source"] for m in data["metadatas"]})

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def reset(self) -> None:
        self.client.delete_collection("documents")
        self.collection = self.client.get_or_create_collection(
            name="documents", metadata={"hnsw:space": "cosine"}
        )
