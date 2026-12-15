from keyword_search import tokenize, score, search

chunks = [
    "The cat sat on the mat.",
    "Dogs chase the cat!",
    "Python is a programming language.",
]

assert tokenize("Hello, World!") == ["hello", "world"]
assert score("the cat", chunks[0]) == 3
assert search("python language", chunks, 2) == [(2, 2)]
assert search("zebra", chunks, 2) == []

print("All tests passed")
print(search("the programming", chunks, 1))