import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from scipy.sparse import issparse


class ContentBasedRecommender:
    def __init__(self, vectorizer, tfidf_matrix, papers):
        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.papers = papers

    def _compute_similarity(self, query_vec, metric):
        if metric == "cosine":
            return cosine_similarity(query_vec, self.tfidf_matrix)[0]

        elif metric == "dot":
            if issparse(query_vec):
                result = query_vec.dot(self.tfidf_matrix.T)
                if issparse(result):
                    return result.toarray()[0]
                return result[0]
            else:
                if issparse(self.tfidf_matrix):
                    result = query_vec.dot(self.tfidf_matrix.T)
                    if issparse(result):
                        return result.toarray()[0]
                    return result[0]
                else:
                    return np.dot(query_vec, self.tfidf_matrix.T)[0]

        elif metric == "euclidean":
            return -euclidean_distances(query_vec, self.tfidf_matrix)[0]

        else:
            raise ValueError(
                "Unknown similarity metric. "
                "Use: cosine | dot | euclidean"
            )

    def recommend(self, user_query, top_k=5, similarity_metric="cosine"):
        query_vec = self.vectorizer.transform([user_query])

        scores = self._compute_similarity(query_vec, similarity_metric)

        results = self.papers.copy()
        results["score"] = scores

        return results.sort_values(
            by="score",
            ascending=False
        ).head(top_k)