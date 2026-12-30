import hybrid
import vector_store
from eval_set import EVAL
from query_clean import clean_query
from retriever import texts, index
import reranker


N = 30
KS = (1, 4, 10, 30)          # 4 = how many chunks the LLM sees
POOL=30

def norm(s):
    return " ".join(s.split()).lower()


norm_texts = [norm(t) for t in texts]
for item in EVAL:
    golds = [norm(g) for g in item["gold"]]
    item["relevant"] = {i for i, t in enumerate(norm_texts) if any(g in t for g in golds)}

# 1. sanity check on the labels
bad = [item["q"] for item in EVAL if not item["relevant"]]
print("questions with NO matching chunk (fix the gold phrase):", len(bad))
for q in bad:
    print("   ", q)
print("avg relevant chunks per question:",
      round(sum(len(i["relevant"]) for i in EVAL) / len(EVAL), 2))
EVAL = [item for item in EVAL if item["relevant"]]

def hybrid_pool(q):
    return [i for i, _ in hybrid.hybrid_search(q, index, POOL)]


RETRIEVERS = {
    "bm25":          lambda q: [i for i, _ in index.search(clean_query(q), N)],
    "vector":        lambda q: [i for i, _ in vector_store.search(q, N)],
    "hybrid":        lambda q: [i for i, _ in hybrid.hybrid_search(q, index, N)],
    "hybrid+rerank": lambda q: [i for i, _ in reranker.rerank(q, hybrid_pool(q), texts, N)],
}


def first_hit(ranking, relevant):
    for pos, chunk_id in enumerate(ranking, start=1):
        if chunk_id in relevant:
            return pos
    return None


def summarize(ranks):
    values = [sum(r is not None and r <= k for r in ranks) / len(ranks) for k in KS]
    mrr = sum(1 / r for r in ranks if r is not None) / len(ranks)
    return values, mrr


results = {
    name: [first_hit(fn(item["q"]), item["relevant"]) for item in EVAL]
    for name, fn in RETRIEVERS.items()
}

print()
print("retriever   " + "  ".join(f"hit@{k:<3}" for k in KS) + "  MRR")
for name, ranks in results.items():
    values, mrr = summarize(ranks)
    print(f"{name:<10}  " + "  ".join(f"{v:<6.2f}" for v in values) + f"  {mrr:.3f}")

print()
print("hit@4 by question type")
types = sorted({item["type"] for item in EVAL})
for name, ranks in results.items():
    parts = []
    for t in types:
        group = [r for item, r in zip(EVAL, ranks) if item["type"] == t]
        parts.append(f"{t}: {sum(r is not None and r <= 4 for r in group)}/{len(group)}")
    print(f"{name:<10}", "  ".join(parts))

print()
print("questions outside the top 4 for hybrid+rerank (rank per retriever):")
for idx, item in enumerate(EVAL):
    r = results["hybrid+rerank"][idx]
    if r is None or r > 4:
        print(item["q"])
        for name in results:
            print("    ", name, results[name][idx])

vector_store.client.close()