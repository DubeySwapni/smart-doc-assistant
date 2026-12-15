from bm25 import idf, score

chunks = [
    "The cat sat on the mat.",
    "Dogs chase the cat!",
    "Python is a programming language.",
]

assert idf("programming", chunks) > idf("the", chunks)
assert score("the programming", chunks[2], chunks) > score("the programming", chunks[0], chunks)
assert score("zebra", chunks[0], chunks) == 0

print("All tests passed")