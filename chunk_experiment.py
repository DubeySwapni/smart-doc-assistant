import numpy as np
import hybrid
import vector_store
from bm25_index import BM25Index
from build_all import build_chunks
from eval_set import EVAL
from query_clean import clean_query

CONFIGS = [(1200, 200), (800, 150), (500, 100), (300, 60)]
BUDGET = 4800   # characters the LLM sees: 4 chunks x 1200
model = vector_store.model


def norm(s):
    return " ".join(s.split()).lower()


def first_hit(ranking, relevant):
    for pos, chunk_id in enumerate(ranking, start=1):
        if chunk_id in relevant:
            return pos
    return None


def hit(ranks, k):
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


# pass 1: chunk the PDF at every size and label the questions
setups = {}
for size, overlap in CONFIGS:
    texts = [d.page_content for d in build_chunks(chunk_size=size, chunk_overlap=overlap)]
    normed = [norm(t) for t in texts]
    relevant = {}
    for qi, item in enumerate(EVAL):
        golds = [norm(g) for g in item["gold"]]
        rel = {i for i, t in enumerate(normed) if any(g in t for g in golds)}
        if rel:
            relevant[qi] = rel
    setups[(size, overlap)] = (texts, relevant)

common = set(range(len(EVAL)))
for texts, relevant in setups.values():
    common &= set(relevant)
print("questions labelled at every size:", len(common), "of", len(EVAL))

# pass 2: run the three retrievers on those questions
for (size, overlap), (texts, relevant) in setups.items():
    index = BM25Index(texts)
    vecs = model.encode(texts, normalize_embeddings=True)
    n = len(texts)
    kb = round(BUDGET / size)
    ranks = {"bm25": [], "vector": [], "hybrid": []}
    for qi in sorted(common):
        q = EVAL[qi]["q"]
        bm25_ids = [i for i, _ in index.search(clean_query(q), n)]
        qvec = model.encode([q], normalize_embeddings=True)[0]
        vec_ids = np.argsort(-(vecs @ qvec))[:n].tolist()
        hyb_ids = [i for i, _ in hybrid.rrf([bm25_ids, vec_ids])]
        for name, ids in (("bm25", bm25_ids), ("vector", vec_ids), ("hybrid", hyb_ids)):
            ranks[name].append(first_hit(ids, relevant[qi]))

    print(f"\nsize {size} / overlap {overlap}: {n} chunks, equal-context k = {kb}")
    print("retriever   hit@1   hit@4   hit@k   MRR")
    for name, rs in ranks.items():
        mrr = sum(1 / r for r in rs if r is not None) / len(rs)
        print(f"{name:<10}  {hit(rs, 1):<6.2f}  {hit(rs, 4):<6.2f}  {hit(rs, kb):<6.2f}  {mrr:.3f}")

vector_store.client.close()