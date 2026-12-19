from src.finance_filings_assistant.vectorestore import FaissVectorStore


def get_retriever(folder: str, kind: str = None):
    """folder: saved index folder.  kind: None (vector only), 'rerank', 'bm25' or 'hybrid'."""
    store = FaissVectorStore(folder)
    store.load()
    if kind in (None, "none", "vector"):
        return store
    if kind == "rerank":
        from src.finance_filings_assistant.rerank import RerankedStore
        return RerankedStore(store, pool=50)
    if kind in ("bm25", "hybrid"):
        from src.finance_filings_assistant.hybrid import HybridStore
        return HybridStore(store, mode=kind, pool=50)
    raise ValueError(f"Unknown retrieval kind: {kind}")