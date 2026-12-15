def top_k_recommendations(scores: list, rated_indices: list, k: int) -> list:
    """
    Returns the highest-scoring unrated item indices.
    """
    rated_set = set(rated_indices)
    
    candidates = [
        (-score, idx) 
        for idx, score in enumerate(scores) 
        if idx not in rated_set
    ]
    
    candidates.sort()
    
    return [idx for _, idx in candidates[:k]]