import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def cosine_sim(query_vec, doc_vecs):
    return cosine_similarity(query_vec, doc_vecs)[0]

def dot_product_sim(query_vec, doc_vecs):
    return np.dot(doc_vecs, query_vec.T).flatten()

def euclidean_sim(query_vec, doc_vecs):
    distances = np.linalg.norm(doc_vecs - query_vec, axis=1)
    return -distances

def compute_similarity(query_vec, doc_vecs, metric="cosine"):
    if metric == "cosine":
        return cosine_sim(query_vec, doc_vecs)
    elif metric == "dot":
        return dot_product_sim(query_vec, doc_vecs)
    elif metric == "euclidean":
        return euclidean_sim(query_vec, doc_vecs)
    else:
        raise ValueError(f"Unknown similarity metric: {metric}")
