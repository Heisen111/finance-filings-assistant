"""
Experiment 3: keyword search (BM25) and hybrid search.
BM25 scores chunks by the exact words they share with the question (like Ctrl+F, rare words count more).
Hybrid runs vector search and BM25, then merges the two ranked lists with Reciprocal Rank Fusion:
a chunk's score is the sum of 1 / (60 + its rank) in each list, so chunks high in BOTH lists win.
"""
import re
from collections import defaultdict

import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text: str):
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)          # 11,588 -> 11588
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)   # fy2019 -> fy, 2019


class HybridStore:
    def __init__(self, store, mode: str = "hybrid", pool: int = 50, rrf_k: int = 60):
        if mode not in ("bm25", "hybrid"):
            raise ValueError("mode must be 'bm25' or 'hybrid'")
        self.store, self.mode, self.pool, self.rrf_k = store, mode, pool, rrf_k
        print(f"[INFO] Building keyword index over {len(store.metadata)} chunks...")
        self.bm25 = BM25Okapi([tokenize(m["text"]) for m in store.metadata])
        print(f"[INFO] Retriever mode: {mode} (pool={pool})")

    def _keyword_ranked(self, query_text: str, n: int):
        scores = self.bm25.get_scores(tokenize(query_text))
        top = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    def query(self, query_text: str, top_k: int = 5, verbose: bool = True):
        pool = max(self.pool, top_k)
        keyword = self._keyword_ranked(query_text, pool)
        if self.mode == "bm25":
            return [{"index": i, "distance": -s, "metadata": self.store.metadata[i], "bm25_score": s}
                    for i, s in keyword[:top_k]]

        vector = self.store.query(query_text, top_k=pool, verbose=verbose)
        fused, vec_dist = defaultdict(float), {}
        for rank, r in enumerate(vector, 1):
            fused[r["index"]] += 1.0 / (self.rrf_k + rank)
            vec_dist[r["index"]] = r["distance"]
        for rank, (i, _) in enumerate(keyword, 1):
            fused[i] += 1.0 / (self.rrf_k + rank)
        order = sorted(fused, key=lambda i: -fused[i])[:top_k]
        return [{"index": i, "distance": vec_dist.get(i, float("nan")),
                 "metadata": self.store.metadata[i], "rrf_score": fused[i]} for i in order]