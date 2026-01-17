from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


def build_tfidf_vectorizer():
    return TfidfVectorizer(
        stop_words="english",
        max_df=0.9,
        min_df=2
    )


def build_bert_vectorizer():
    try:
        from transformers import AutoTokenizer, AutoModel
        import torch

        class BERTVectorizer:
            def __init__(self):
                self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
                self.model = AutoModel.from_pretrained('bert-base-uncased')
                self.model.eval()

            def transform(self, texts):
                embeddings = []
                with torch.no_grad():
                    for text in texts:
                        inputs = self.tokenizer(text, return_tensors='pt',
                                                truncation=True, max_length=512,
                                                padding=True)
                        outputs = self.model(**inputs)
                        embedding = outputs.last_hidden_state.mean(dim=1).numpy()
                        embeddings.append(embedding[0])
                return np.array(embeddings)

            def fit_transform(self, texts):
                return self.transform(texts)

        return BERTVectorizer()
    except ImportError:
        raise ImportError("transformers and torch required for BERT vectorizer")


def build_sentence_transformer_vectorizer():
    try:
        from sentence_transformers import SentenceTransformer

        class SentenceTransformerVectorizer:
            def __init__(self):
                self.model = SentenceTransformer('all-MiniLM-L6-v2')

            def transform(self, texts):
                return self.model.encode(texts)

            def fit_transform(self, texts):
                return self.model.encode(texts)

        return SentenceTransformerVectorizer()
    except ImportError:
        raise ImportError("sentence-transformers required for Sentence Transformer vectorizer")


def build_vectorizer(method="tfidf"):
    if method == "tfidf":
        return build_tfidf_vectorizer()
    elif method == "bert":
        return build_bert_vectorizer()
    elif method == "sentence_transformer":
        return build_sentence_transformer_vectorizer()
    else:
        raise ValueError(f"Unknown vectorization method: {method}")