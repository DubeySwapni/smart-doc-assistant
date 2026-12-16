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

def score(query:str, chunk:str, chunks:list[str], k1: float =1.5, b: float=0.75)-> float:
    count= Counter(tokenize(chunk))
    length=len(tokenize(chunk))
    avgLength=sum(len(tokenize(c)) for c in chunks)/ len(chunks) if chunks else 1.0
    total=0.0
    for word in set(tokenize(query)):
        tf=count[word]
        if tf==0:
            continue
        numerator=tf*(k1+1)
        denominator=tf+ k1 * (1-b +b*length/avgLength)
        total += (numerator/denominator) * idf(word,chunks)

    return total

def search(query: str, chunks: list[str], k: int) -> list[tuple[int,float]] :
    if k<=0 or not chunks or not query.strip():
        return []
    
    queryToken=tokenize(query)
    if not queryToken:
        return []
    
    results: list[tuple[int, int]]=[]
    for i, chunk in enumerate(chunks):
        s=score(query, chunk, chunks)
        if s>0:
            results.append((i,s))

    results.sort(key= lambda pair: (-pair[1], pair[0]))
    return results[:k]
