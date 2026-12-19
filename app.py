import sys

from src.finance_filings_assistant.search import RAGSearch

DEFAULT_QUESTION = "By drawing conclusions from the information stated only in the income statement, what is Amazon's FY2019 net income attributable to shareholders (in USD millions)?"

# python app.py                                   -> default Amazon question, faiss_store_ctx, vector search
# python app.py "your question"                   -> your question
# python app.py --store faiss_store_bge           -> use a different index folder
# python app.py --retrieval hybrid                -> hybrid search ('bm25' and 'rerank' also work)
# Build new indexes first with:  python build_index.py bge
def get_option(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


if __name__ == "__main__":
    store_dir = get_option("--store", "faiss_store_ctx")
    retrieval = get_option("--retrieval")
    skip = {"--store", "--retrieval", store_dir, retrieval}
    question = " ".join(a for a in sys.argv[1:] if a not in skip and not a.startswith("--")) or DEFAULT_QUESTION

    rag = RAGSearch(store_dir, retrieval=retrieval)
    out = rag.answer(question, top_k=10)

    print("\nQUESTION:", question)
    print("\nRETRIEVED (file, page):")
    for doc, page in out["sources"]:
        print(f"  {doc}  page {page}")
    print("\nANSWER:\n" + out["answer"])