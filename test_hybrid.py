from hybrid import rrf

# your hand calculation
assert [i for i, _ in rrf([[0, 1, 2], [2, 0, 1]])] == [0, 2, 1]

# a chunk found by only one ranking still appears
assert len(rrf([[0], [1]])) == 2

print("All tests passed")