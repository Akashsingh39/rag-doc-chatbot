"""End-to-end RAG pipeline: ingest documents, then answer questions with citations."""
from pathlib import Path
from typing import Dict, List, Optional

from .chunking import chunk_text
from .config import Config
from .llm import LLM
from .loaders import SUPPORTED, load_file
from .vectorstore import VectorStore


class RAGPipeline:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.store = VectorStore(self.config.chroma_dir, self.config.embedding_model)
        self._llm: Optional[LLM] = None

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = LLM(self.config.anthropic_api_key, self.config.claude_model, self.config.max_tokens)
        return self._llm

    # ---------- indexing ----------
    def ingest_file(self, path: str) -> int:
        chunks, metas = [], []
        for text, meta in load_file(path):
            for i, c in enumerate(chunk_text(text, self.config.chunk_size, self.config.chunk_overlap)):
                chunks.append(c)
                metas.append({**meta, "chunk": i})
        return self.store.add_chunks(chunks, metas)

    def ingest_path(self, path: str) -> Dict[str, int]:
        """Ingest a single file or every supported file in a folder."""
        p = Path(path)
        files = [p] if p.is_file() else [f for f in sorted(p.rglob("*")) if f.suffix.lower() in SUPPORTED]
        return {f.name: self.ingest_file(str(f)) for f in files}

    # ---------- querying ----------
    def ask(self, question: str, history: Optional[List[Dict]] = None) -> Dict:
        history = history or []
        query = self.llm.rewrite_question(question, history)
        hits = self.store.query(query, self.config.top_k)
        if not hits:
            return {"answer": "No documents have been indexed yet. Upload a file first.",
                    "sources": [], "query": query}
        answer = self.llm.answer(question, hits, history)
        return {"answer": answer, "sources": hits, "query": query}
