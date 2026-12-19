import json
import os
import pickle
from pathlib import Path
from typing import List, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.finance_filings_assistant.embedding import EmbeddingPipeline
from src.finance_filings_assistant.context import add_context_prefix

DEFAULT_MODEL = "all-MiniLM-L6-v2"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class FaissVectorStore:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = None,
                 chunk_size: int = 1000, chunk_overlap: int = 200,
                 add_context: bool = False, normalize: bool = True):
        self.persist_dir = persist_dir
        self.embedding_model = embedding_model or DEFAULT_MODEL
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.add_context = add_context      # prefix chunks with file, page and title
        self.normalize = normalize          # new builds normalize; old stores are loaded as they were built
        self.index = None
        self.metadata = []
        self._model = None                  # loaded lazily, so keyword-only runs never load a model

    # ---------- model ----------
    @property
    def model(self):
        if self._model is None:
            print(f"[INFO] Loading embedding model: {self.embedding_model}")
            self._model = SentenceTransformer(self.embedding_model)
            print(f"[INFO] max sequence length: {self._model.max_seq_length} tokens | device: {self._model.device}")
        return self._model

    def _batch_size(self):
        return 8 if "qwen3" in self.embedding_model.lower() else 32

    def _encode_docs(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(texts, batch_size=self._batch_size(), show_progress_bar=True,
                                normalize_embeddings=self.normalize)
        return np.asarray(emb, dtype="float32")

    def _encode_query(self, text: str) -> np.ndarray:
        name = self.embedding_model.lower()
        kwargs = {}
        if "qwen3-embedding" in name:
            kwargs["prompt_name"] = "query"          # Qwen3 wants an instruction on queries, not on documents
        elif "bge" in name:
            text = BGE_QUERY_PREFIX + text           # BGE's recommended query prefix
        emb = self.model.encode([text], normalize_embeddings=self.normalize, **kwargs)
        return np.asarray(emb, dtype="float32")

    # ---------- build / save / load ----------
    def build_from_documents(self, documents: List[Any]):
        print(f"[INFO] Building vector store from {len(documents)} raw documents...")
        chunker = EmbeddingPipeline(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        chunks = chunker.chunk_documents(documents)
        if self.add_context:
            chunks = add_context_prefix(chunks, documents)
        print(f"[INFO] Generating embeddings for {len(chunks)} chunks...")
        embeddings = self._encode_docs([c.page_content for c in chunks])
        # "page" is 0-based (same as FinanceBench's evidence_page_num). Use "page", not "page_label".
        metadatas = [
            {
                "text": chunk.page_content,
                "doc_name": Path(chunk.metadata.get("source", "")).stem,
                "page": chunk.metadata.get("page"),
            }
            for chunk in chunks
        ]
        self.index, self.metadata = None, []       # building always starts from empty
        self.add_embeddings(embeddings, metadatas)
        self.save()
        print(f"[INFO] Vector store built and saved to {self.persist_dir}")

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        if metadatas:
            self.metadata.extend(metadatas)
        print(f"[INFO] Added {embeddings.shape[0]} vectors to Faiss index.")

    def save(self):
        os.makedirs(self.persist_dir, exist_ok=True)
        faiss.write_index(self.index, os.path.join(self.persist_dir, "faiss.index"))
        with open(os.path.join(self.persist_dir, "metadata.pkl"), "wb") as f:
            pickle.dump(self.metadata, f)
        config = {
            "embedding_model": self.embedding_model, "add_context": self.add_context,
            "normalize": self.normalize, "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap, "num_chunks": len(self.metadata),
        }
        with open(os.path.join(self.persist_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        print(f"[INFO] Saved Faiss index, metadata and config to {self.persist_dir}")

    def load(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            raise FileNotFoundError(f"No index in '{self.persist_dir}'. Build one first, e.g.: python build_index.py bge")
        cfg_path = os.path.join(self.persist_dir, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
            if cfg["embedding_model"] != self.embedding_model:
                self._model = None
            self.embedding_model = cfg["embedding_model"]
            self.add_context = cfg.get("add_context", self.add_context)
            self.normalize = cfg.get("normalize", False)
        else:
            self.normalize = False                 # stores built before config.json existed were not normalized
        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"[INFO] Loaded index ({len(self.metadata)} chunks, model {self.embedding_model}) from {self.persist_dir}")

    # ---------- search ----------
    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        D, I = self.index.search(query_embedding, top_k)
        results = []
        for idx, dist in zip(I[0], D[0]):
            if idx == -1:  # FAISS returns -1 when it has fewer than top_k results
                continue
            meta = self.metadata[idx] if idx < len(self.metadata) else None
            results.append({"index": int(idx), "distance": float(dist), "metadata": meta})
        return results

    def query(self, query_text: str, top_k: int = 5, verbose: bool = True):
        if verbose:
            print(f"[INFO] Querying vector store for: '{query_text}'")
        return self.search(self._encode_query(query_text), top_k=top_k)