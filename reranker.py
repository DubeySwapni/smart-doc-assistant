from sentence_transformers import CrossEncoder

model=CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

def rerank(query: str, candidate_ids: list[int], texts: list[str], k: int) -> list[tuple[int, float]]:
    """Re-order candidate chunk ids by how well each chunk answers the query."""
    if not candidate_ids:
        return []
    pairs = [(query, texts[i]) for i in candidate_ids]
    scores = model.predict(pairs)
    ranked = sorted(zip(candidate_ids, scores), key=lambda item: -item[1])
    return [(i, float(s)) for i, s in ranked[:k]]