"""Retrieval engine: TF-IDF vector search with cited, extractive answers.

This is the RAG core. It deliberately depends only on a small interface
(``index`` / ``search`` / ``answer``) so the TF-IDF vectoriser can later be
swapped for dense embeddings (e.g. sentence-transformers) and the extractive
answerer for an LLM, without touching the API layer.
"""

from __future__ import annotations

import logging
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .text import Chunk, split_sentences

logger = logging.getLogger(__name__)

_STOP = {
    "what", "which", "who", "whom", "when", "where", "why", "how", "is",
    "are", "was", "were", "the", "a", "an", "of", "in", "on", "for", "to",
    "does", "do", "did", "can", "could", "should", "would", "many", "much",
}


class RetrievalEngine:
    """In-memory TF-IDF index over document chunks."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def index(self, chunks: list[Chunk]) -> None:
        """(Re)build the index from all chunks."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._vectorizer, self._matrix = None, None
            return
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        self._matrix = self._vectorizer.fit_transform(
            [c.text for c in self._chunks]
        )
        logger.info("Indexed %d chunks", len(self._chunks))

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Return the top-k most relevant chunks with cosine scores."""
        if self._matrix is None or self._vectorizer is None or not query.strip():
            return []
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).ravel()
        order = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in order:
            if scores[idx] <= 0:
                continue
            chunk = self._chunks[int(idx)]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "document_title": chunk.document_title,
                    "chunk_index": chunk.index,
                    "score": round(float(scores[idx]), 4),
                    "text": chunk.text,
                }
            )
        return results

    def answer(self, question: str, top_k: int = 3) -> dict:
        """Answer a question extractively, with citations to source chunks.

        The answer sentence is the sentence inside the retrieved chunks with
        the strongest overlap with the question's content words; a second
        supporting sentence is appended when it also matches well.
        """
        hits = self.search(question, top_k=top_k)
        if not hits:
            return {
                "question": question,
                "answer": (
                    "I could not find relevant information in the indexed "
                    "documents. Try rephrasing, or upload a document that "
                    "covers this topic."
                ),
                "confidence": 0.0,
                "citations": [],
            }

        query_terms = {
            w for w in re.findall(r"[a-z0-9']+", question.lower())
            if w not in _STOP and len(w) > 2
        }
        scored: list[tuple[float, str, dict]] = []
        for rank, hit in enumerate(hits):
            for sentence in split_sentences(hit["text"]):
                words = set(re.findall(r"[a-z0-9']+", sentence.lower()))
                overlap = len(query_terms & words)
                if overlap == 0:
                    continue
                # Reward term coverage, retrieval score; penalise rambling.
                score = (
                    overlap / max(len(query_terms), 1)
                    + hit["score"]
                    - 0.002 * len(sentence.split())
                    - 0.01 * rank
                )
                scored.append((score, sentence, hit))

        if not scored:  # Fall back to the top chunk's first sentence.
            top = hits[0]
            sentences = split_sentences(top["text"])
            answer_text = sentences[0] if sentences else top["text"]
            citations = [self._citation(top)]
            confidence = top["score"]
        else:
            scored.sort(key=lambda item: item[0], reverse=True)
            chosen = [scored[0]]
            for candidate in scored[1:]:
                if (
                    candidate[1] != chosen[0][1]
                    and candidate[0] >= 0.65 * chosen[0][0]
                ):
                    chosen.append(candidate)
                    break
            answer_text = " ".join(item[1] for item in chosen)
            seen: set[str] = set()
            citations = []
            for _, _, hit in chosen:
                if hit["chunk_id"] not in seen:
                    seen.add(hit["chunk_id"])
                    citations.append(self._citation(hit))
            confidence = round(float(hits[0]["score"]), 4)

        return {
            "question": question,
            "answer": answer_text,
            "confidence": confidence,
            "citations": citations,
            "retrieved_chunks": hits,
        }

    @staticmethod
    def _citation(hit: dict) -> dict:
        return {
            "chunk_id": hit["chunk_id"],
            "document_id": hit["document_id"],
            "document_title": hit["document_title"],
            "chunk_index": hit["chunk_index"],
            "score": hit["score"],
            "excerpt": hit["text"][:280],
        }
