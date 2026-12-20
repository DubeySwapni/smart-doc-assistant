import bm25
import vector_search
from query_clean import clean_query
from collections import defaultdict

def rrf(rankings: list[list[int]], k:int =60)-> list[tuple[int,float]]:
    scores: defaultdict[int, float]=defaultdict(float)
    for ranking in rankings:
        for rank, chunkIdx in enumerate(ranking,start=1):
            scores[chunkIdx]+=1.0/(k+rank)

    return sorted(scores.items(), key=lambda item: (-item[-1], item[0]))
                  

def hybrid_search(query: str, chunks: list[str], first_k: int)->list[tuple[int, float]]:
    if first_k<=0 or not chunks or not query.strip():
        return []
    
    n=len(chunks)
    bm25Hit = bm25.search(clean_query(query), chunks, n)    
    vectorHit= vector_search.search(query,chunks,n)
    bm25Ranking=[chunkIdx for chunkIdx, _ in bm25Hit]
    vectorRanking=[chunkIdx for chunkIdx, _ in vectorHit]
    fused=rrf([bm25Ranking, vectorRanking])
    return fused[:first_k]

