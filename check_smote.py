import hybrid
from chunker import chunk_text
from load_pdf import load_pdf

text = load_pdf("/Users/swapnidubey/Downloads/DataScience_ExamReady_Notes.pdf")
chunks = chunk_text(text, 200, 40)

for q in [
    "what do you mean by SMOTE?",
    "SMOTE",
    "what is SMOTE and how does it work",
]:
    print(q, [i for i, _ in hybrid.hybrid_search(q, chunks, 3)])