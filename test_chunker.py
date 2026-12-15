from chunker import chunk_text

text= "one two three four five six seven eight nine ten"

assert chunk_text(text, 4, 1)== [
    "one two three four",
    "four five six seven",
    "seven eight nine ten",
]

assert chunk_text("", 4,1)==[]
assert chunk_text("hello world", 4, 1)==  ["hello world"]

try: 
    chunk_text(text, 4, 4)
    raise AssertionError("should have raised ValueError")

except ValueError:
    pass

print("All tests passed")
