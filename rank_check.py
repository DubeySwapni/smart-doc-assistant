import hybrid
import vector_store
from query_clean import clean_query
from retriever import docs, texts, index

q = "what do you mean by SMOTE?"
n = len(texts)
rankings = {
    "bm25":   [i for i, _ in index.search(clean_query(q), n)],
    "vector": [i for i, _ in vector_store.search(q, n)],
    "hybrid": [i for i, _ in hybrid.hybrid_search(q, index, n)],
}


def norm(s):
    return " ".join(s.split())


for i, d in enumerate(docs):
    t = norm(d.page_content)
    if "Pick a minority point" in t or "Synthetic Minority" in t:
        print("chunk", i, "page", d.metadata["page"],
              "| heading:", "Synthetic Minority" in t,
              "| formula:", "x_new = x_i" in t,
              "| steps:", "Pick a minority point" in t,
              "| limits:", "Limits: can create noisy points" in t)
        for name, ranking in rankings.items():
            print("    ", name, "rank", ranking.index(i) + 1 if i in ranking else "not returned")

vector_store.client.close()