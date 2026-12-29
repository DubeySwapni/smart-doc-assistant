import time
import bm25
import vector_store
from retriever import retrieve, texts, index

for q in ["what do you mean by SMOTE?", "rich people hide their salary", "how do I handle outliers?"]:
    start = time.time()
    results = retrieve(q, 3)
    print(q, round(time.time() - start, 2), "s")
    for doc, score in results:
        print("  page", doc.metadata["page"], round(score, 4), "|",
              doc.page_content[:100].replace("\n", " "))

q = "what do you mean by SMOTE?"
t = time.time(); index.search(q, len(texts)); print("bm25 only:", round(time.time() - t, 3))
t = time.time(); vector_store.search(q, len(texts)); print("qdrant only:", round(time.time() - t, 3))
vector_store.client.close()