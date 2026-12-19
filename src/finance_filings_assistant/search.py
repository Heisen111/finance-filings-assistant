import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from src.finance_filings_assistant.retrievers import get_retriever

load_dotenv()


class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store_ctx", retrieval: str = None):
        # retrieval: None (vector only), 'hybrid', 'bm25' or 'rerank'
        self.retriever = get_retriever(persist_dir, retrieval)

        # .env (project root) needs:  GROQ_API_KEY=...   and   GROQ_MODEL=...
        api_key = os.getenv("GROQ_API_KEY")
        model_name = os.getenv("GROQ_MODEL")
        if not api_key or not model_name:
            raise RuntimeError("Set GROQ_API_KEY and GROQ_MODEL in your .env file.")
        self.llm = ChatGroq(groq_api_key=api_key, model_name=model_name, temperature=0)
        print(f"[INFO] Groq LLM initialized: {model_name}")

    def answer(self, query: str, top_k: int = 5) -> dict:
        """Returns {"answer", "sources": [(doc_name, page)], "input_tokens", "output_tokens"}"""
        results = [r for r in self.retriever.query(query, top_k=top_k, verbose=False) if r["metadata"]]
        if not results:
            return {"answer": "No relevant documents found.", "sources": [], "input_tokens": None, "output_tokens": None}

        context = "\n\n".join(
            f"[{r['metadata']['doc_name']}, page {r['metadata']['page']}]\n{r['metadata']['text']}"
            for r in results
        )
        prompt = (
            "Answer the question using ONLY the context below. "
            "Cite the document name and page like (AMAZON_2019_10K, p. 37). "
            "If the answer is not in the context, say you cannot find it. "
            "Show the numbers you used if you did a calculation.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nANSWER:"
        )
        response = self.llm.invoke([prompt])
        usage = getattr(response, "usage_metadata", None) or {}
        return {
            "answer": response.content,
            "sources": [(r["metadata"]["doc_name"], r["metadata"]["page"]) for r in results],
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
        }