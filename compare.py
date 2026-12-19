import bm25
import vector_search
import hybrid

chunks = [
    "The cat sat on the mat.",
    "Dogs chase the cat!",
    "Python is a programming language.",
    "A kitten is resting on a rug.",
    "How to cook pasta in boiling water.",
]

for q in ["kitten resting on a rug", "feline sleeping on carpet", "coding in python"]:
    print(q)
    print("  bm25:  ", bm25.search(q, chunks, 2))
    print("  vector:", vector_search.search(q, chunks, 2))
    print("  hybrid:", hybrid.hybrid_search(q, chunks, 2))