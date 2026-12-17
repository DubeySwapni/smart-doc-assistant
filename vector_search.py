import numpy as np 
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def cosineSimilarity(a, b) -> float:
    dot=np.dot(a,b)
    len1=np.linalg.norm(a)
    len2=np.linalg.norm(b)
    if len1==0.0 or len2==0.0:
        return 0.0
    similarity=dot/(len1 * len2)
    return float(similarity)

def search(query: str, chunks: list[str], k:int) -> list[tuple[int, float]]:
    if k<=0 or not chunks or not query.strip():
        return []
    
    chunkVecs=model.encode(chunks)
    queryVec=model.encode(query)

    scored:list[tuple[int,float]]=[
        (idx, cosineSimilarity(queryVec,chunkVec))
        for idx, chunkVec in enumerate(chunkVecs)
    ]

    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:k]


