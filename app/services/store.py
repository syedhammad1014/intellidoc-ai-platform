"""Document store: owns documents, their chunks, and the retrieval index."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .retrieval import RetrievalEngine
from .text import Chunk, chunk_text, word_count

logger = logging.getLogger(__name__)


@dataclass
class Document:
    id: str
    title: str
    text: str
    source: str = "text"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    chunks: list[Chunk] = field(default_factory=list)

    def public(self, include_text: bool = False) -> dict:
        data = {
            "id": self.id,
            "title": self.title,
            "source": self.source,
            "created_at": self.created_at,
            "words": word_count(self.text),
            "chunk_count": len(self.chunks),
        }
        if include_text:
            data["text"] = self.text
        return data


class DocumentStore:
    """Thread-unsafe by design (single-process demo); swap for a DB in prod."""

    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}
        self.engine = RetrievalEngine()

    def add(self, title: str, text: str, source: str = "text") -> Document:
        doc_id = uuid.uuid4().hex[:12]
        document = Document(id=doc_id, title=title.strip(), text=text, source=source)
        document.chunks = chunk_text(text, doc_id, document.title)
        self._documents[doc_id] = document
        self._reindex()
        logger.info(
            "Added document %s (%s, %d chunks)",
            doc_id, document.title, len(document.chunks),
        )
        return document

    def get(self, document_id: str) -> Document | None:
        return self._documents.get(document_id)

    def list(self) -> list[Document]:
        return list(self._documents.values())

    def delete(self, document_id: str) -> bool:
        if document_id not in self._documents:
            return False
        del self._documents[document_id]
        self._reindex()
        return True

    def stats(self) -> dict:
        return {
            "documents": len(self._documents),
            "chunks": self.engine.chunk_count,
            "total_words": sum(word_count(d.text) for d in self._documents.values()),
        }

    def _reindex(self) -> None:
        all_chunks = [c for doc in self._documents.values() for c in doc.chunks]
        self.engine.index(all_chunks)
