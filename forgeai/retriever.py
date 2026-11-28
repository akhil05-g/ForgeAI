"""ForgeAI — BM25 Retriever.

Lexical retrieval over document chunks using rank_bm25.
"""

import heapq
import re
from typing import List, Tuple

from rank_bm25 import BM25Okapi

from forgeai.schemas import Chunk


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """BM25Okapi index over Chunk objects."""

    def __init__(self, chunks: List[Chunk]):
        self.chunks = list(chunks)
        self._tokenized = [_tokenize(c.text) for c in self.chunks]
        if self.chunks and any(self._tokenized):
            self._bm25 = BM25Okapi(self._tokenized)
        else:
            self._bm25 = None

    def search_with_scores(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        """Return top-k chunks with their BM25 scores."""
        if not self.chunks or self._bm25 is None or not query or not query.strip():
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        k = max(1, top_k)
        scores = self._bm25.get_scores(tokens)
        top_pairs = heapq.nlargest(k, enumerate(scores), key=lambda pair: pair[1])
        results: List[Tuple[Chunk, float]] = []
        for idx, score in top_pairs:
            if score > 0:
                results.append((self.chunks[idx], float(score)))

        # BM25Okapi IDF is 0 when df >= N/2 (common in tiny 1-2 chunk corpora).
        # Fall back to exact token-overlap scoring when BM25 yields no positive scores.
        if not results:
            q_set = set(tokens)
            overlaps: List[Tuple[int, float]] = []
            for idx, doc_tokens in enumerate(self._tokenized):
                overlap = len(q_set & set(doc_tokens))
                if overlap > 0:
                    overlaps.append((idx, float(overlap) / max(1, len(q_set))))
            for idx, score in heapq.nlargest(k, overlaps, key=lambda pair: pair[1]):
                results.append((self.chunks[idx], score))

        return results

    def search(self, query: str, top_k: int = 5) -> List[Chunk]:
        """Return top-k chunks most relevant to the query."""
        return [chunk for chunk, _ in self.search_with_scores(query, top_k=top_k)]
