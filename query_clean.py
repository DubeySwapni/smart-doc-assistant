from keyword_search import tokenize

STOPWORDS = {"what", "do", "you", "in", "is","are","how","why","i", "can", "of", "to","from", "will", "the", "on","by","it","a","an","he","she","they","them","cant","and","does"}   

def clean_query(query: str) -> str:
    tokens = tokenize(query)
    kept = [token for token in tokens if token not in STOPWORDS]
    if not kept:
        return query
    return " ".join(kept)
   