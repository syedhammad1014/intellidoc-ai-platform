"""Text processing utilities: sentence splitting, chunking, tokenisation."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z\-']+")


@dataclass(frozen=True)
class Chunk:
    """A retrievable slice of a document."""

    chunk_id: str
    document_id: str
    document_title: str
    index: int
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, preserving abbreviations reasonably well."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = _SENTENCE_RE.split(cleaned)
    return [p.strip() for p in parts if len(p.strip()) > 2]


def chunk_text(
    text: str,
    document_id: str,
    document_title: str,
    max_words: int = 90,
    overlap_words: int = 25,
) -> list[Chunk]:
    """Sentence-aware chunking with word overlap.

    Sentences are packed greedily up to ``max_words``; the next chunk starts
    with the trailing sentences of the previous one (``overlap_words`` budget)
    so answers that straddle a boundary are still retrievable.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    current: list[str] = []
    current_words = 0

    def flush() -> None:
        if current:
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}::chunk-{len(chunks)}",
                    document_id=document_id,
                    document_title=document_title,
                    index=len(chunks),
                    text=" ".join(current),
                )
            )

    for sentence in sentences:
        words = len(sentence.split())
        if current and current_words + words > max_words:
            flush()
            # Build overlap from trailing sentences.
            overlap: list[str] = []
            overlap_count = 0
            for prev in reversed(current):
                prev_words = len(prev.split())
                if overlap_count + prev_words > overlap_words:
                    break
                overlap.insert(0, prev)
                overlap_count += prev_words
            current = overlap
            current_words = overlap_count
        current.append(sentence)
        current_words += words
    flush()
    return chunks


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def reading_time_minutes(text: str, wpm: int = 200) -> float:
    return round(max(word_count(text), 1) / wpm, 2)
