import time
import vector_store

for q in ["what do you mean by SMOTE?", "SMOTE", "rich people hide their salary"]:
    start = time.time()
    results = vector_store.search(q, 3)
    print(q, round(time.time() - start, 3), "s")
    for idx, score in results:
        print("  ", idx, round(score, 4))


vector_store.client.close()