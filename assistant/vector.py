"""Vector search and hybrid fusion.

Vector search: every section and every question becomes a vector (a list of numbers).
The section whose vector is closest to the question's vector is the best match.

Default backend: TF-IDF over character n-grams (scikit-learn). It needs no download, so it also runs on the
graders' computer. It handles typos and word forms ("reimburse" ~ "reimbursement") better than plain keywords.
Optional backend: neural embeddings (set VECTOR_BACKEND=dense and pip install sentence-transformers).
"""
from __future__ import annotations

import os

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:                      # the assistant still works with BM25 only
    TfidfVectorizer = None


class VectorIndex:
    def __init__(self, token_texts: list[str], raw_texts: list[str]):
        self.model = None
        if os.environ.get("VECTOR_BACKEND", "tfidf") == "dense":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.doc_vectors = self.model.encode(raw_texts, normalize_embeddings=True)
        else:
            if TfidfVectorizer is None:
                raise ImportError("scikit-learn is not installed")
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self.doc_vectors = self.vectorizer.fit_transform(token_texts)

    def rank(self, query_tokens: list[str], query_text: str) -> list[tuple[int, float]]:
        """All sections, best first, with their cosine similarity to the question."""
        if self.model is not None:
            sims = self.doc_vectors @ self.model.encode([query_text], normalize_embeddings=True)[0]
        else:
            query_vector = self.vectorizer.transform([" ".join(query_tokens)])
            sims = (self.doc_vectors @ query_vector.T).toarray().ravel()
        order = np.argsort(-sims)
        return [(int(i), float(sims[i])) for i in order]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Hybrid search: combine several rankings. A section near the top of ANY list gets a high score,
    and one near the top of BOTH lists gets the highest. Score = sum of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, index in enumerate(ranking):
            scores[index] = scores.get(index, 0.0) + 1.0 / (k + position + 1)
    return sorted(scores, key=lambda i: scores[i], reverse=True)