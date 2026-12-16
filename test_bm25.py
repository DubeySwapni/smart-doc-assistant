from bm25 import idf, score

chunks = [
    "The cat sat on the mat.",
    "Dogs chase the cat!",
    "Python is a programming language.",
]

assert idf("programming", chunks) > idf("the", chunks)
assert score("the programming", chunks[2], chunks) > score("the programming", chunks[0], chunks)
assert score("zebra", chunks[0], chunks) == 0


# repetition should help, but less and less
docs = ["cat", "cat " * 10, "dog"]
assert score("cat", docs[0], docs) < score("cat", docs[1], docs) < 2 * score("cat", docs[0], docs)

# same match, shorter chunk should win
docs = ["cat dog", "cat dog fish bird cow", "sun"]
assert score("cat", docs[0], docs) > score("cat", docs[1], docs)

print("All tests passed")

from bm25 import search

chunks = [
    "The cat sat on the mat.",
    "Dogs chase the cat!",
    "Python is a programming language.",
]

assert search("the programming", chunks, 1)[0][0] == 2
assert search("zebra", chunks, 2) == []
print("search tests passed")