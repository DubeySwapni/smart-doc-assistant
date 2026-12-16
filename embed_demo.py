from sentence_transformers import SentenceTransformer

model=SentenceTransformer("all-MiniLM-L6-v2")

sentences=[
    "The cat sat on the mat.",
    "A kitten is resting on a rug.",
    "Python is a programming language.",
]

vecs=model.encode(sentences)

import numpy as np

def cosine_similarity(a, b) -> float:
    dot=np.dot(a,b)
    len1=np.linalg.norm(a)
    len2=np.linalg.norm(b)
    similarity=dot/(len1*len2)
    return similarity

assert abs(cosine_similarity(vecs[0], vecs[0]) - 1.0) < 1e-5
print(cosine_similarity(vecs[0], vecs[1]))   # cat vs kitten
print(cosine_similarity(vecs[0], vecs[2]))   # cat vs python

print(vecs.shape)
print(vecs[0][:5])