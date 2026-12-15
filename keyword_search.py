import string
from collections import Counter
def tokenize (text: str) -> list[str]:
    removePunctuation= str.maketrans("","", string.punctuation)
    clean=text.lower().translate(removePunctuation)
    tokens=clean.split()

    return tokens

# test="hwllo!, WOrlds h?ow are RTWUHA"
# token=tokenize(test)
# print(token)

def score (query: str, chunk: str) -> int:
    queryToken=set(tokenize(query))
    if not queryToken:
        return 0
    count= Counter(tokenize(chunk))
    return sum(count[token] for token in queryToken)

def search(query: str, chunks: list[str], k: int) -> list[tuple[int,int]] :
    if k<=0 or not chunks or not query.strip():
        return []
    
    queryToken=tokenize(query)
    if not queryToken:
        return []
    
    results: list[tuple[int, int]]=[]
    for i, chunk in enumerate(chunks):
        s=score(query, chunk)
        if s>0:
            results.append((i,s))

    results.sort(key= lambda pair: (-pair[1], pair[0]))
    return results[:k]


