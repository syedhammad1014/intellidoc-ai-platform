"""IntelliDoc AI Platform — FastAPI application.

Full-stack document intelligence: upload documents, ask questions with cited
answers (RAG-style TF-IDF retrieval), and analyse text (summary, keywords,
sentiment). Works fully offline — no API key required.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .models import AnalyzeRequest, AskRequest, DocumentCreate, MAX_TEXT_CHARS
from .services.analysis import analyze
from .services.store import DocumentStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("intellidoc")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SAMPLE_DIR = BASE_DIR.parent / "data" / "sample_documents"

app = FastAPI(
    title="IntelliDoc AI Platform",
    description=(
        "Document intelligence API: RAG-style question answering with "
        "citations, extractive summarisation, keyword extraction and "
        "sentiment analysis. Offline-first, no API key required."
    ),
    version="1.0.0",
)
store = DocumentStore()


def _load_samples() -> None:
    """Preload bundled sample documents so the demo works instantly."""
    if not SAMPLE_DIR.exists():
        return
    for path in sorted(SAMPLE_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        title = path.stem.replace("_", " ").title()
        store.add(title=title, text=text, source=f"sample:{path.name}")


_load_samples()


# --------------------------------------------------------------------------- UI
@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ------------------------------------------------------------------------ meta
@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok", "service": "intellidoc-ai-platform", **store.stats()}


@app.get("/api/stats", tags=["meta"])
def stats() -> dict:
    return store.stats()


# ------------------------------------------------------------------- documents
@app.post("/api/documents", status_code=201, tags=["documents"])
def create_document(payload: DocumentCreate) -> dict:
    document = store.add(title=payload.title, text=payload.text)
    return document.public()


@app.post("/api/documents/upload", status_code=201, tags=["documents"])
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Upload a .txt or .pdf document; text is extracted and indexed."""
    filename = file.filename or "document"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".txt", ".pdf", ".md"}:
        raise HTTPException(415, "Only .txt, .md and .pdf files are supported.")
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, "File too large (max 10 MB).")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("PDF extraction failed")
            raise HTTPException(422, f"Could not extract PDF text: {exc}") from exc
    else:
        text = raw.decode("utf-8", errors="replace")

    text = text.strip()
    if len(text) < 50:
        raise HTTPException(422, "Document contains too little extractable text.")
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS]
    document = store.add(
        title=Path(filename).stem.replace("_", " ").title(),
        text=text,
        source=f"upload:{filename}",
    )
    return document.public()


@app.get("/api/documents", tags=["documents"])
def list_documents() -> list[dict]:
    return [doc.public() for doc in store.list()]


@app.get("/api/documents/{document_id}", tags=["documents"])
def get_document(document_id: str) -> dict:
    document = store.get(document_id)
    if document is None:
        raise HTTPException(404, "Document not found.")
    return document.public(include_text=True)


@app.delete("/api/documents/{document_id}", tags=["documents"])
def delete_document(document_id: str) -> dict:
    if not store.delete(document_id):
        raise HTTPException(404, "Document not found.")
    return {"deleted": document_id, **store.stats()}


@app.get("/api/documents/{document_id}/analysis", tags=["analysis"])
def document_analysis(document_id: str) -> dict:
    document = store.get(document_id)
    if document is None:
        raise HTTPException(404, "Document not found.")
    return {"document": document.public(), **analyze(document.text)}


# ------------------------------------------------------------------------- ask
@app.post("/api/ask", tags=["ask"])
def ask(payload: AskRequest) -> dict:
    if store.stats()["documents"] == 0:
        raise HTTPException(400, "No documents indexed yet. Upload one first.")
    return store.engine.answer(payload.question, top_k=payload.top_k)


@app.post("/api/search", tags=["ask"])
def search(payload: AskRequest) -> dict:
    return {
        "query": payload.question,
        "results": store.engine.search(payload.question, top_k=payload.top_k),
    }


# --------------------------------------------------------------------- analyse
@app.post("/api/analyze", tags=["analysis"])
def analyze_text(payload: AnalyzeRequest) -> dict:
    return analyze(
        payload.text,
        summary_sentences=payload.summary_sentences,
        keyword_count=payload.keyword_count,
    )
