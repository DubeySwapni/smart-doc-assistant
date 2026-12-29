import bm25
import vector_store
from query_clean import clean_query
from collections import defaultdict
from bm25_index import BM25Index

def rrf(rankings: list[list[int]], k:int =60)-> list[tuple[int,float]]:
    scores: defaultdict[int, float]=defaultdict(float)
    for ranking in rankings:
        for rank, chunkIdx in enumerate(ranking,start=1):
            scores[chunkIdx]+=1.0/(k+rank)

    return sorted(scores.items(), key=lambda item: (-item[-1], item[0]))
                  

def hybrid_search(query: str,index: BM25Index, first_k: int)->list[tuple[int, float]]:
    if first_k<=0 or not query.strip():
        return []
    
    n = index.n
    bm25Hit = index.search(clean_query(query), n)
    vectorHit = vector_store.search(query, n)
    bm25Ranking=[chunkIdx for chunkIdx, _ in bm25Hit]
    vectorRanking=[chunkIdx for chunkIdx, _ in vectorHit]
    fused=rrf([bm25Ranking, vectorRanking])
    return fused[:first_k]

