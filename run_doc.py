from load_pdf import load_pdf

from chunker import chunk_text
import time
import hybrid
text = load_pdf("/Users/swapnidubey/Downloads/DataScience_ExamReady_Notes.pdf")

chunks = chunk_text(text, 200, 40)
print("chunks:", len(chunks))

questions = [
    "what are the steps in data science life cycle?",
    "what do you mean by SMOTE?",
    "why can't I just fill every blank with the average?",
    "what kind of missing data is it when rich people hide their salary?",
    "how do I handle outliers?",
]

for q in questions:
    print("Q:", q)
    start = time.time()
    results = hybrid.hybrid_search(q, chunks, 3)
    print("time:", round(time.time() - start, 2), "seconds")

    for idx, score in results:
        print(idx, score)
        print(chunks[idx][:300])
        print("---")

