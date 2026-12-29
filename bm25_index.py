import math
from collections import Counter, defaultdict

from keyword_search import tokenize


class BM25Index:
    def __init__(self, chunks: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.counts = [Counter(tokenize(c)) for c in chunks]    # word counts per chunk
        self.lengths = [sum(c.values()) for c in self.counts]   # words per chunk
        self.n = len(chunks)
        self.avg_length = sum(self.lengths) / self.n if self.n else 1.0

        self.postings = defaultdict(list)                       # word -> chunk ids containing it
        for chunk_id, counter in enumerate(self.counts):
            for word in counter:
                self.postings[word].append(chunk_id)

    def idf(self, word: str) -> float:
        df = len(self.postings.get(word, []))
        return math.log((self.n - df + 0.5) / (df + 0.5) + 1)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = defaultdict(float)
        for word in set(tokenize(query)):
            idf = self.idf(word)
            for chunk_id in self.postings.get(word, []):
                tf = self.counts[chunk_id][word]
                norm = 1 - self.b + self.b * self.lengths[chunk_id] / self.avg_length
                scores[chunk_id] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]