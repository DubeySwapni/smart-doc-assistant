import hybrid
from bm25_index import BM25Index
from build_all import build_chunks

docs = build_chunks()
texts = [d.page_content for d in docs]
index = BM25Index(texts)


def retrieve(query: str, k: int = 4):
    hits = hybrid.hybrid_search(query, index, k)
    return [(docs[i], score) for i, score in hits]