import time

import hybrid
import reranker
import vector_store
from retriever import docs, texts, index

for q in ["what do you mean by SMOTE?",
          "why is it wrong to augment data before splitting into train and test?"]:
    ids = [i for i, _ in hybrid.hybrid_search(q, index, 30)]
    reranker.rerank(q, ids, texts, 4)                      # warm-up call
    start = time.time()
    top = reranker.rerank(q, ids, texts, 4)
    print(q, round(time.time() - start, 2), "s")
    for i, score in top:
        print("  chunk", i, "page", docs[i].metadata["page"], round(score, 3), "|",
              " ".join(texts[i].split())[:90])

vector_store.client.close()