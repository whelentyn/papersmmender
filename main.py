import time
from scipy.sparse import issparse
from src.arxiv_fetcher import fetch_papers
from src.text_vectorizer import build_vectorizer
from src.recommender import ContentBasedRecommender
from src.rag_explainer import explain_with_openrouter, print_explanation
from src.config import OPENROUTER_MODELS, FREE_MODELS
from src.evaluation import ComprehensiveEvaluator


def main():
    user_query = input("Enter your research interest: ").strip()

    print("\nAvailable vectorization methods:")
    print("1. tfidf - TF-IDF (fast, sparse)")
    print("2. bert - BERT embeddings (slower, dense)")
    print("3. sentence_transformer - Sentence Transformers (balanced)")
    vectorization_method = input(
        "Choose vectorization method (tfidf/bert/sentence_transformer) [tfidf]: ").strip().lower() or "tfidf"

    similarity_metric = input("Choose similarity metric (cosine/dot/euclidean) [cosine]: ").strip().lower() or "cosine"

    print("\n" + "=" * 80)
    print("LLM MODEL SELECTION (OpenRouter - All FREE)")
    print("=" * 80)
    print("\nAvailable models:")
    print("1. mistralai/devstral-2512:free - Mistral Devstral 25.12")
    print("2. xiaomi/mimo-v2-flash:free - Xiaomi MiMo v2 Flash")
    print("3. nvidia/nemotron-nano-12b-v2-vl:free - NVIDIA Nemotron Nano 12B")
    print("4. deepseek/deepseek-r1-0528:free - DeepSeek R1")
    print("5. meta-llama/llama-3.1-405b-instruct:free - Llama 3.1 405B (most capable)")

    model_choice = input("\nChoose model (1/2/3/4/5) [5]: ").strip() or "5"

    model_map = {
        "1": "mistralai/devstral-2512:free",
        "2": "xiaomi/mimo-v2-flash:free",
        "3": "nvidia/nemotron-nano-12b-v2-vl:free",
        "4": "deepseek/deepseek-r1-0528:free",
        "5": "meta-llama/llama-3.1-405b-instruct:free"
    }
    selected_model = model_map.get(model_choice, "meta-llama/llama-3.1-405b-instruct:free")

    print(f"\n{'=' * 80}")
    print(f"Configuration:")
    print(f"  Query: {user_query}")
    print(f"  Vectorization: {vectorization_method}")
    print(f"  Similarity: {similarity_metric}")
    print(f"  Model: {selected_model}")
    print(f"{'=' * 80}\n")

    papers = fetch_papers(query=user_query, max_results=20)
    if papers.empty:
        print("No papers found for your query.")
        return

    papers["text"] = papers["title"] + " " + papers["abstract"]

    print(f"Vectorizing with {vectorization_method}...")
    vectorization_start = time.time()
    vectorizer = build_vectorizer(method=vectorization_method)
    vectors = vectorizer.fit_transform(papers["text"])
    vectorization_time = time.time() - vectorization_start
    print(f"Vectorization completed in {vectorization_time:.2f}s")

    recommender = ContentBasedRecommender(vectorizer=vectorizer, tfidf_matrix=vectors, papers=papers)
    recommended = recommender.recommend(user_query=user_query, top_k=5, similarity_metric=similarity_metric)

    print("\n=== TOP RECOMMENDED PAPERS ===")
    for idx, row in recommended.iterrows():
        print(f"""
📄 {row['title']}
👤 {row['authors']}
📅 {row['year']}
🔗 {row['url']}
⭐ Similarity score: {row['score']:.4f}
""")

    print(f"\nGenerating explanation with {selected_model}...")
    llm_start = time.time()
    explanation = explain_with_openrouter(user_query, recommended, model_name=selected_model)
    llm_generation_time = time.time() - llm_start

    print("\n=== LLM EXPLANATION ===\n")
    print_explanation(explanation)

    evaluator = ComprehensiveEvaluator()
    scores = recommended['score'].values

    metrics = evaluator.evaluate_full_pipeline(
        user_query=user_query,
        vectorizer=vectorizer,
        vectorization_time=vectorization_time,
        scores=scores,
        llm_response=explanation,
        llm_generation_time=llm_generation_time,
        texts=papers["text"].tolist()
    )

    evaluator.print_metrics(metrics,
                            title=f"Evaluation: {vectorization_method} + {similarity_metric} + {selected_model}")

    return metrics


if __name__ == "__main__":
    main()