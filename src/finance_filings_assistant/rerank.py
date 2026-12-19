"""
Experiment 2: reranker.
Vector search grabs a pool of candidate chunks (cheap, fuzzy). A cross-encoder then reads
the question together with each candidate and re-sorts the pool (slower, much sharper).
Wrap any store that has .query(text, top_k, verbose) and the wrapper has the same method.
"""
from sentence_transformers import CrossEncoder


class RerankedStore:
    def __init__(self, store, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", pool: int = 50):
        self.store = store
        self.pool = pool                      # how many vector-search candidates to rerank
        self.model = CrossEncoder(model_name)
        print(f"[INFO] Loaded reranker: {model_name} (pool={pool})")

    def query(self, query_text: str, top_k: int = 5, verbose: bool = True):
        pool = max(self.pool, top_k)
        candidates = [r for r in self.store.query(query_text, top_k=pool, verbose=verbose) if r["metadata"]]
        if not candidates:
            return []
        scores = self.model.predict([(query_text, c["metadata"]["text"]) for c in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -float(scores[i]))
        reranked = []
        for i in order[:top_k]:
            item = dict(candidates[i])
            item["rerank_score"] = float(scores[i])
            reranked.append(item)
        return reranked