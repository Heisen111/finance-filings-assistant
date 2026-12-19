"""
Experiment 1: give every chunk its file name, page and page title before embedding.
Pure Python, no heavy imports.
"""
from pathlib import Path


def build_page_headers(documents):
    """Map (doc_name, page) -> the first few meaningful lines of that page (its title)."""
    headers = {}
    for d in documents:
        key = (Path(d.metadata.get("source", "")).stem, d.metadata.get("page"))
        lines = [
            ln.strip() for ln in d.page_content.split("\n")
            if ln.strip() and ln.strip().lower() != "table of contents"
        ]
        headers[key] = " ".join(lines[:3])[:150]
    return headers


def add_context_prefix(chunks, documents):
    """Put 'AMAZON 2019 10K | page 37 | <page title>' at the start of every chunk's text."""
    headers = build_page_headers(documents)
    for chunk in chunks:
        doc_name = Path(chunk.metadata.get("source", "")).stem
        page = chunk.metadata.get("page")
        header = headers.get((doc_name, page), "")
        prefix = f"{doc_name.replace('_', ' ')} | page {page} | {header}\n"
        chunk.page_content = prefix + chunk.page_content
    return chunks