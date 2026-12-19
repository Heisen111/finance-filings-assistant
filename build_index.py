"""
Build a new vector index with a different embedding model. Run from the project root:
    python build_index.py bge        -> faiss_store_bge      (BAAI/bge-small-en-v1.5, fast)
    python build_index.py bgebase    -> faiss_store_bgebase  (BAAI/bge-base-en-v1.5, slower, usually better)
    python build_index.py qwen3      -> faiss_store_qwen3    (Qwen/Qwen3-Embedding-0.6B, biggest, needs a GPU to be quick)
Your existing faiss_store and faiss_store_ctx are never touched.
Watch the "device:" line it prints. "cpu" means slow, "cuda" means your GPU is being used.
"""
import sys
import time

from src.finance_filings_assistant.data_loader import load_all_document
from src.finance_filings_assistant.vectorestore import FaissVectorStore

MODELS = {
    "bge": ("BAAI/bge-small-en-v1.5", "faiss_store_bge"),
    "bgebase": ("BAAI/bge-base-en-v1.5", "faiss_store_bgebase"),
    "qwen3": ("Qwen/Qwen3-Embedding-0.6B", "faiss_store_qwen3"),
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in MODELS:
        raise SystemExit(f"Usage: python build_index.py {{{'|'.join(MODELS)}}}")
    model_name, folder = MODELS[sys.argv[1]]
    t0 = time.time()
    docs = load_all_document("data/pdfs")
    store = FaissVectorStore(folder, embedding_model=model_name, add_context=True, normalize=True)
    store.build_from_documents(docs)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes -> {folder}")
    print(f"Evaluate it with:  python evaluate.py vector_{sys.argv[1]}   and   python evaluate.py hybrid_{sys.argv[1]}")