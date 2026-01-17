import numpy as np
from sklearn.metrics import ndcg_score
import time
from collections import Counter
import re
from scipy.sparse import issparse


def diversity(similarities):
    return 1 - similarities.mean()


def precision_at_k(similarities, threshold=0.3):
    relevant = similarities >= threshold
    return relevant.sum() / len(similarities)


def ndcg_at_k(scores, k=5):
    if len(scores) == 0:
        return 0.0
    relevance = np.array([scores[:k]])
    ideal = np.array([sorted(scores[:k], reverse=True)])
    return ndcg_score(ideal, relevance)


def mean_reciprocal_rank(scores, threshold=0.3):
    for i, score in enumerate(scores, 1):
        if score >= threshold:
            return 1.0 / i
    return 0.0


class SimilarityMetricsEvaluator:
    def __init__(self):
        self.metrics = {}

    def evaluate(self, scores, ground_truth_relevant_indices=None):
        metrics = {
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'max_score': np.max(scores),
            'min_score': np.min(scores),
            'diversity': diversity(scores),
            'precision_at_5': precision_at_k(scores[:5], threshold=0.3),
            'ndcg_at_5': ndcg_at_k(scores, k=5),
            'mrr': mean_reciprocal_rank(scores, threshold=0.3)
        }
        return metrics


class VectorizationMetricsEvaluator:
    def __init__(self):
        self.metrics = {}

    def evaluate(self, vectorizer, texts, vectorization_time):
        if hasattr(vectorizer, 'fit_transform'):
            vectors = vectorizer.fit_transform(texts)
        else:
            vectors = vectorizer.transform(texts)

        if issparse(vectors):
            vectors_array = vectors.toarray()
        else:
            vectors_array = vectors

        metrics = {
            'vectorization_time': vectorization_time,
            'vector_dimension': vectors_array.shape[1],
            'sparsity': np.sum(vectors_array == 0) / vectors_array.size if vectors_array.size > 0 else 0,
            'mean_vector_norm': np.mean(np.linalg.norm(vectors_array, axis=1)),
            'std_vector_norm': np.std(np.linalg.norm(vectors_array, axis=1))
        }
        return metrics


class LLMMetricsEvaluator:
    def __init__(self):
        self.metrics = {}

    def evaluate(self, response, generation_time, user_query):
        word_count = len(response.split())
        char_count = len(response)
        sentence_count = len(re.split(r'[.!?]+', response))

        query_words = set(user_query.lower().split())
        response_words = set(response.lower().split())
        query_coverage = len(query_words.intersection(response_words)) / len(query_words) if query_words else 0

        metrics = {
            'generation_time': generation_time,
            'word_count': word_count,
            'char_count': char_count,
            'sentence_count': sentence_count,
            'avg_sentence_length': word_count / sentence_count if sentence_count > 0 else 0,
            'query_term_coverage': query_coverage,
            'response_length_category': 'short' if word_count < 100 else 'medium' if word_count < 300 else 'long'
        }
        return metrics


class ComprehensiveEvaluator:
    def __init__(self):
        self.similarity_evaluator = SimilarityMetricsEvaluator()
        self.vectorization_evaluator = VectorizationMetricsEvaluator()
        self.llm_evaluator = LLMMetricsEvaluator()
        self.results = []

    def evaluate_full_pipeline(self, user_query, vectorizer, vectorization_time,
                               scores, llm_response, llm_generation_time, texts):
        result = {
            'query': user_query,
            'similarity_metrics': self.similarity_evaluator.evaluate(scores),
            'vectorization_metrics': self.vectorization_evaluator.evaluate(
                vectorizer, texts, vectorization_time
            ),
            'llm_metrics': self.llm_evaluator.evaluate(
                llm_response, llm_generation_time, user_query
            )
        }
        self.results.append(result)
        return result

    def compare_results(self, results_list):
        comparison = {
            'similarity_comparison': {},
            'vectorization_comparison': {},
            'llm_comparison': {}
        }

        for metric_type in ['similarity_metrics', 'vectorization_metrics', 'llm_metrics']:
            all_metrics = {}
            for result in results_list:
                config_name = f"{result.get('method', 'unknown')}_{result.get('similarity', 'unknown')}_{result.get('model', 'unknown')}"
                all_metrics[config_name] = result[metric_type]
            comparison[f"{metric_type.replace('_metrics', '')}_comparison"] = all_metrics

        return comparison

    def print_metrics(self, metrics, title="Evaluation Metrics"):
        print(f"\n{'=' * 80}")
        print(f"{title:^80}")
        print(f"{'=' * 80}\n")

        if 'similarity_metrics' in metrics:
            print("SIMILARITY METRICS:")
            for key, value in metrics['similarity_metrics'].items():
                print(f"  {key:25s}: {value:.4f}")

        if 'vectorization_metrics' in metrics:
            print("\nVECTORIZATION METRICS:")
            for key, value in metrics['vectorization_metrics'].items():
                if isinstance(value, float):
                    print(f"  {key:25s}: {value:.4f}")
                else:
                    print(f"  {key:25s}: {value}")

        if 'llm_metrics' in metrics:
            print("\nLLM METRICS:")
            for key, value in metrics['llm_metrics'].items():
                if isinstance(value, float):
                    print(f"  {key:25s}: {value:.4f}")
                elif isinstance(value, int):
                    print(f"  {key:25s}: {value}")
                else:
                    print(f"  {key:25s}: {value}")

        print(f"\n{'=' * 80}\n")