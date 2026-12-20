"""import bm25
import vector_search
from chunker import chunk_text
from load_pdf import load_pdf

text = load_pdf("/Users/swapnidubey/Downloads/DataScience_ExamReady_Notes.pdf")
chunks = chunk_text(text, 200, 40)
q = "what do you mean by SMOTE?"

# 1. Which chunks actually contain the answer?
smote_counts: dict[int, int] = {}
for i, c in enumerate(chunks):
    n = c.lower().count("smote")
    if n:
        smote_counts[i] = n
        print(f"chunk {i} has smote x {n}")

if not smote_counts:
    raise RuntimeError("No chunk contained 'smote'.")

# Pick the chunk with the most mentions (tie-break by earliest index)
right_chunk = max(smote_counts, key=lambda idx: (smote_counts[idx], -idx))
print(f"\nRight chunk: {right_chunk} (smote x {smote_counts[right_chunk]})")

# 2. Top 3 from each retriever, separately, with 150 characters each
print("\n--- BM25 Top 3 ---")
for idx, score in bm25.search(q, chunks, 3):
    preview = chunks[idx].replace("\n", " ")[:150]
    print(f"  chunk {idx} (score={score:.4f}): {preview}")

print("\n--- Vector Top 3 ---")
for idx, score in vector_search.search(q, chunks, 3):
    preview = chunks[idx].replace("\n", " ")[:150]
    print(f"  chunk {idx} (score={score:.4f}): {preview}")

# 3. Rank of the right chunk in each full ranking (1-based)
bm25_full = [idx for idx, _ in bm25.search(q, chunks, len(chunks))]
vector_full = [idx for idx, _ in vector_search.search(q, chunks, len(chunks))]

bm25_rank = bm25_full.index(right_chunk) + 1 if right_chunk in bm25_full else None
vector_rank = vector_full.index(right_chunk) + 1 if right_chunk in vector_full else None

print(f"\nFull ranking position of right chunk ({right_chunk}):")
print(f"  BM25:   {bm25_rank} / {len(bm25_full)}")
print(f"  Vector: {vector_rank} / {len(vector_full)}")

print(chunks[69])
print("=========")
print(chunks[20])

for q in ["what do you mean by SMOTE?", "SMOTE", "what is SMOTE and how does it work"]:
    ranking = [i for i, _ in bm25.search(q, chunks, len(chunks))]
    print(q)
    print("  top 3:", ranking[:3])

"""

from query_clean import clean_query

assert clean_query("what do you mean by SMOTE?") == "mean smote"
assert clean_query("is it not good") == "not good"
assert clean_query("what is the") == "what is the"   # all stopwords, so fall back