import sys

import vector_store
from generate import answer

full = "--full" in sys.argv
questions = [a for a in sys.argv[1:] if a != "--full"] or ["what do you mean by SMOTE?"]
for q in questions:
    result = answer(q)
    print("Q:", q)
    print(result["answer"])
    for s in result["sources"]:
        shown = s["text"] if full else s["text"][:120]
        print(f"  [{s['n']}] page {s['page']}: {shown}")
    print()
vector_store.client.close()