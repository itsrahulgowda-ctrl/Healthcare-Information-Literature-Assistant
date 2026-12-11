"""M3 RAG Retriever over approved public-health educational documents.

Supports:
1. TF-IDF + token-overlap lexical scoring using NumPy (always available, zero network).
2. Optional Gemini Embeddings (`gemini-embedding-001`) + FAISS (if installed) or NumPy cosine similarity.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.schemas import RetrievedSource

try:
    import faiss  # type: ignore
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "may", "me", "my", "of",
    "on", "or", "should", "that", "the", "this", "to", "what", "when",
    "which", "who", "why", "with", "you", "your",
}


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


class PublicHealthRAGRetriever:
    """Retrieves grounded passages strictly from APPROVED public-health documents."""

    def __init__(
        self,
        corpus_path: str | Path,
        genai_client: Any = None,
        embedding_model: str = "gemini-embedding-001",
        use_embeddings: bool = False,
    ) -> None:
        self.corpus_path = Path(corpus_path)
        self.genai_client = genai_client
        self.embedding_model = embedding_model
        self.use_embeddings = bool(use_embeddings and genai_client is not None)

        df = pd.read_csv(self.corpus_path)
        # Enforce approved-only corpus constraint
        self.df = df[df["approved_status"].astype(str).str.upper() == "APPROVED"].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No APPROVED documents found in {self.corpus_path}")

        self._combined_texts = [
            f"{row.title}. Topic: {row.topic}. {row.content}"
            for row in self.df.itertuples(index=False)
        ]

        # Build TF-IDF index (always available for deterministic & fallback retrieval)
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.array([])
        self._tfidf_matrix: np.ndarray = np.array([])
        self._build_tfidf_index()

        # Optional dense Gemini embedding index (with optional FAISS)
        self._dense_matrix: np.ndarray | None = None
        self._faiss_index: Any = None
        if self.use_embeddings:
            self._try_build_dense_index()

    def _build_tfidf_index(self) -> None:
        tokenized_docs = [_tokenize(text) for text in self._combined_texts]
        doc_freq: Counter[str] = Counter()
        for tokens in tokenized_docs:
            doc_freq.update(set(tokens))

        self._vocab = {term: idx for idx, term in enumerate(sorted(doc_freq.keys()))}
        n_docs = len(tokenized_docs)
        n_terms = len(self._vocab)
        self._idf = np.zeros(n_terms, dtype=np.float32)
        for term, idx in self._vocab.items():
            self._idf[idx] = math.log((1.0 + n_docs) / (1.0 + doc_freq[term])) + 1.0

        mat = np.zeros((n_docs, n_terms), dtype=np.float32)
        for doc_idx, tokens in enumerate(tokenized_docs):
            if not tokens:
                continue
            counts = Counter(tokens)
            for term, count in counts.items():
                col = self._vocab[term]
                tf = 1.0 + math.log(count)
                mat[doc_idx, col] = tf * self._idf[col]
            norm = float(np.linalg.norm(mat[doc_idx]))
            if norm > 0:
                mat[doc_idx] /= norm
        self._tfidf_matrix = mat

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        response = self.genai_client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
        )
        vectors = [emb.values for emb in response.embeddings]
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def _try_build_dense_index(self) -> None:
        try:
            self._dense_matrix = self._embed_texts(self._combined_texts)
            if HAS_FAISS and self._dense_matrix is not None:
                dim = self._dense_matrix.shape[1]
                index = faiss.IndexFlatIP(dim)
                index.add(self._dense_matrix)
                self._faiss_index = index
        except Exception:
            # Gracefully fall back to TF-IDF index if API/network is unavailable
            self._dense_matrix = None
            self._faiss_index = None

    def _tfidf_scores(self, query: str) -> np.ndarray:
        tokens = _tokenize(query)
        if not tokens or not self._vocab:
            return np.zeros(len(self.df), dtype=np.float32)
        q_vec = np.zeros(len(self._vocab), dtype=np.float32)
        counts = Counter(tokens)
        for term, count in counts.items():
            if term in self._vocab:
                col = self._vocab[term]
                q_vec[col] = (1.0 + math.log(count)) * self._idf[col]
        norm = float(np.linalg.norm(q_vec))
        if norm == 0:
            return np.zeros(len(self.df), dtype=np.float32)
        q_vec /= norm
        return self._tfidf_matrix @ q_vec

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.08,
    ) -> tuple[list[RetrievedSource], bool]:
        """Return top-k approved sources and a boolean indicating low retrieval confidence."""
        if not query.strip():
            return [], True

        method = "tfidf_cosine"
        scores = self._tfidf_scores(query)

        if self._dense_matrix is not None:
            try:
                q_emb = self._embed_texts([query])
                if self._faiss_index is not None:
                    dense_scores_raw, dense_indices = self._faiss_index.search(q_emb, len(self.df))
                    dense_scores = np.zeros(len(self.df), dtype=np.float32)
                    for pos, doc_idx in enumerate(dense_indices[0]):
                        if doc_idx >= 0:
                            dense_scores[doc_idx] = float(dense_scores_raw[0][pos])
                    method = "gemini_embedding_faiss_hybrid"
                else:
                    dense_scores = (self._dense_matrix @ q_emb[0]).astype(np.float32)
                    method = "gemini_embedding_cosine_hybrid"
                scores = 0.65 * dense_scores + 0.35 * scores
            except Exception:
                method = "tfidf_cosine"

        ranked_indices = np.argsort(-scores)[:top_k]
        results: list[RetrievedSource] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_score:
                continue
            row = self.df.iloc[int(idx)]
            results.append(
                RetrievedSource(
                    doc_id=str(row["doc_id"]),
                    title=str(row["title"]),
                    topic=str(row["topic"]),
                    source_org=str(row["source_org"]),
                    publication_year=int(row["publication_year"]),
                    reading_level=str(row["reading_level"]),
                    url_reference=str(row["url_reference"]),
                    content=str(row["content"]),
                    score=round(score, 4),
                    retrieval_method=method,
                )
            )

        low_confidence = len(results) == 0 or results[0].score < min_score
        return results, low_confidence

    def get_corpus_dataframe(self) -> pd.DataFrame:
        return self.df.copy()
