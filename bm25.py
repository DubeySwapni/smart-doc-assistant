import math
from collections import Counter

from keyword_search import tokenize

def idf(word: str, chunks: list[str]) -> float:
    target=word.lower()
    N=len(chunks)
    df=0
    for chunk in chunks:
        if target in set(tokenize(chunk)):
            df+=1

    return math.log(((N-df+0.5)/(df+0.5))+1)

def score(query:str, chunk:str, chunks:list[str])-> float:
    count= Counter(tokenize(chunk))
    total=0.0
    for word in set(tokenize(query)):
        total += count[word]*idf(word,chunks)

    return total
