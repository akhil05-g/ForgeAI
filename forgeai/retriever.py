"""ForgeAI — Hybrid Retriever (BM25 + Semantic Dense / TF-IDF + RRF).

Preserves the BM25Retriever class interface for backward compatibility while
combining lexical BM25Okapi precision, CPU ONNX dense embeddings (or TF-IDF
cosine fallback), Reciprocal Rank Fusion, and compound-query decomposition.
"""

import heapq
import math
import os
import re
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from forgeai.schemas import Chunk

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "will", "must", "can", "per", "not", "all", "any", "into",
    "what", "which", "when", "where", "who", "how", "does", "about",
}


def _tokenize(text: str) -> List[str]:
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    expanded: List[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]", tok):
                if len(part) >= 2:
                    expanded.append(part)
    return expanded


@lru_cache(maxsize=1)
def _get_embed_model(model_name: str = "BAAI/bge-small-en-v1.5"):
    from fastembed import TextEmbedding  # type: ignore

    return TextEmbedding(model_name=model_name)


class BM25Retriever:
    """Hybrid BM25Okapi + Dense/TF-IDF retriever over Chunk objects."""

    def __init__(self, chunks: List[Chunk], use_dense: bool = True):
        self.chunks = list(chunks)
        self._tokenized = [_tokenize(f"{c.source_file} {c.text}") for c in self.chunks]
        if self.chunks and any(self._tokenized):
            self._bm25: Optional[BM25Okapi] = BM25Okapi(self._tokenized)
        else:
            self._bm25 = None

        self._dense_matrix: Optional[np.ndarray] = None
        self._tfidf_fallback = False
        self._vocab: Dict[str, int] = {}
        self._idf: Dict[str, float] = {}

        if not self.chunks:
            return

        disable_dense = os.environ.get("FORGEAI_NO_DENSE", "").lower() in ("1", "true")
        if use_dense and not disable_dense and len(self.chunks) >= 4:
            try:
                model = _get_embed_model()
                passages = [f"passage: {c.source_file}\n{c.text}" for c in self.chunks]
                vecs = np.vstack(list(model.embed(passages))).astype(np.float32)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                self._dense_matrix = vecs / norms
                return
            except Exception:
                pass

        self._tfidf_fallback = True
        self._build_tfidf(self._tokenized)

    def _build_tfidf(self, corpus_tokens: List[List[str]]) -> None:
        vocab: Dict[str, int] = {}
        df: Counter = Counter()
        for toks in corpus_tokens:
            for t in set(toks):
                df[t] += 1
                if t not in vocab:
                    vocab[t] = len(vocab)
        self._vocab = vocab
        n_docs = max(1, len(corpus_tokens))
        self._idf = {
            t: math.log((1 + n_docs) / (1 + cnt)) + 1.0 for t, cnt in df.items()
        }
        mat = np.zeros((len(corpus_tokens), max(1, len(vocab))), dtype=np.float32)
        for i, toks in enumerate(corpus_tokens):
            counts = Counter(toks)
            for t, c in counts.items():
                mat[i, vocab[t]] = (1.0 + math.log(c)) * self._idf[t]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._dense_matrix = mat / norms

    def _embed_query(self, query: str) -> Optional[np.ndarray]:
        if self._dense_matrix is None:
            return None
        if self._tfidf_fallback:
            toks = _tokenize(query)
            vec = np.zeros((max(1, len(self._vocab)),), dtype=np.float32)
            counts = Counter(toks)
            for t, c in counts.items():
                if t in self._vocab:
                    vec[self._vocab[t]] = (1.0 + math.log(c)) * self._idf[t]
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 0 else vec

        model = _get_embed_model()
        vec = list(model.embed([f"query: {query}"]))[0].astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def _score_single(self, query: str) -> np.ndarray:
        tokens = _tokenize(query)
        n = len(self.chunks)
        if not tokens or self._bm25 is None:
            return np.zeros((n,), dtype=np.float32)

        bm25_raw = np.asarray(self._bm25.get_scores(tokens), dtype=np.float32)
        q_set = {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS}
        lex_cov = np.zeros((n,), dtype=np.float32)
        if q_set:
            for i, doc_toks in enumerate(self._tokenized):
                d_set = set(doc_toks)
                lex_cov[i] = sum(1 for t in q_set if t in d_set) / len(q_set)

        bm25_sat = np.where(bm25_raw > 0, bm25_raw / (bm25_raw + 3.5), 0.0)
        bm25_cal = np.maximum(bm25_sat, lex_cov * 0.85)

        dense_raw = np.zeros((n,), dtype=np.float32)
        q_vec = self._embed_query(query)
        if q_vec is not None and self._dense_matrix is not None:
            dense_raw = self._dense_matrix @ q_vec

        if self._tfidf_fallback:
            dense_cal = np.clip(dense_raw, 0.0, 1.0)
            alpha = 0.35
        else:
            dense_cal = np.clip((dense_raw - 0.48) / 0.36, 0.0, 1.0)
            alpha = 0.50

        hybrid = (1.0 - alpha) * bm25_cal + alpha * dense_cal

        # RRF boost for chunks strong in both lexical and semantic signals
        bm25_order = np.argsort(-bm25_raw)
        dense_order = np.argsort(-dense_raw)
        rrf = np.zeros((n,), dtype=np.float32)
        k_rrf = 30.0
        for rank, idx in enumerate(bm25_order[:20]):
            if bm25_cal[idx] > 0.12:
                rrf[idx] += 1.0 / (k_rrf + rank + 1)
        for rank, idx in enumerate(dense_order[:20]):
            if dense_cal[idx] > 0.12:
                rrf[idx] += 1.0 / (k_rrf + rank + 1)

        return np.clip(hybrid + 1.4 * rrf, 0.0, 1.0)

    @staticmethod
    def _decompose_query(query: str) -> List[str]:
        parts = re.split(
            r"\b(?:and|plus|versus|vs\.?|including|along\s+with)\b|[,;?]+",
            query,
            flags=re.IGNORECASE,
        )
        sub_queries: List[str] = []
        for p in parts:
            clean = re.sub(r"\s+", " ", p).strip()
            toks = [t for t in _tokenize(clean) if len(t) >= 3 and t not in _STOPWORDS]
            if len(toks) >= 2 and len(clean) >= 8:
                sub_queries.append(clean)
        return list(dict.fromkeys(sub_queries))[:4]

    def search_with_scores(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        """Return top-k chunks with calibrated hybrid scores in [0, 1]."""
        if not self.chunks or self._bm25 is None or not query or not query.strip():
            return []

        k = max(1, top_k)
        scores = self._score_single(query)

        # Decompose compound queries on multi-chunk corpora for multi-doc recall
        if len(self.chunks) >= 5:
            sub_queries = self._decompose_query(query)
            if len(sub_queries) >= 2:
                for sq in sub_queries:
                    sub_scores = self._score_single(sq)
                    scores = np.maximum(scores, sub_scores * 0.95)

        top_pairs = heapq.nlargest(k, enumerate(scores), key=lambda pair: pair[1])
        return [
            (self.chunks[idx], round(float(score), 4))
            for idx, score in top_pairs
            if float(score) > 0.0
        ]

    def search(self, query: str, top_k: int = 5) -> List[Chunk]:
        """Return top-k chunks most relevant to the query."""
        return [chunk for chunk, _ in self.search_with_scores(query, top_k=top_k)]
