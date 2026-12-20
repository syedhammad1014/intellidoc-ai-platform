![Project Poster](poster.jpg)

# IntelliDoc AI Platform

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-16%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

**Full-stack document intelligence:** upload documents, ask questions in
natural language, and get answers **with citations to the exact source
passages** — plus extractive summarisation, keyword extraction and sentiment
analysis. Built with FastAPI and a RAG-style TF-IDF retrieval engine that runs
**fully offline with no API key**, and is architected so the vectoriser can be
swapped for dense embeddings and the extractive answerer for an LLM without
touching the API layer.

> Built by **Syed Hammad Ali** — Artificial Intelligence Engineer
> (Machine Learning · Deep Learning · Computer Vision · NLP · Generative AI)
> [LinkedIn](https://www.linkedin.com/in/syed-hammad-ali-shah-620286417)

---

## ✨ Features

| Feature | Description |
|---|---|
| 💬 **Cited Q&A (RAG-style)** | Sentence-aware chunking → TF-IDF vector index → cosine retrieval → extractive answer with source citations & confidence score |
| 📄 **Document ingestion** | Paste text or upload `.txt` / `.md` / `.pdf` (text extracted with pypdf), auto-chunked and indexed |
| 📝 **Extractive summary** | TF-IDF centrality ranking with position bonus |
| 🔑 **Keyword extraction** | Unigram + bigram TF-IDF with de-duplication |
| 💭 **Sentiment analysis** | Transparent lexicon scoring with hit counts |
| 🖥️ **Polished web UI** | Responsive dark UI served by FastAPI — ask, upload, analyse |
| 🐳 **Docker ready** | `Dockerfile` + `docker-compose.yml` with healthcheck |
| 🧪 **Tested & evaluated** | 16 pytest tests + a QA evaluation harness with real metrics |

## 🏗️ Architecture

```mermaid
flowchart LR
    U[Web UI / API client] -->|REST| API[FastAPI app<br/>app/main.py]
    API --> STORE[DocumentStore<br/>app/services/store.py]
    STORE --> CHUNK[Sentence-aware chunking<br/>app/services/text.py]
    CHUNK --> ENGINE[RetrievalEngine<br/>TF-IDF + cosine<br/>app/services/retrieval.py]
    API --> ANALYSIS[Analysis<br/>summary · keywords · sentiment<br/>app/services/analysis.py]
    ENGINE -->|answer + citations| API
```

**Design decision:** the retrieval engine exposes a small interface
(`index` / `search` / `answer`). Replacing TF-IDF with sentence-transformer
embeddings + FAISS, and the extractive answerer with an LLM call, is a
contained change inside `app/services/retrieval.py` — see Roadmap.

## 📊 Evaluation results (real run)

Evaluated on a bundled 15-question QA set across 3 sample documents
(13 chunks). Reproduce with `python scripts/evaluate.py` → `metrics.json`.

| Metric | Result |
|---|---|
| Retrieval accuracy @1 | **100%** (15/15) |
| Retrieval accuracy @3 | **100%** (15/15) |
| Mean answer term recall | **100%** |
| Mean retrieval confidence (cosine) | 0.268 |

*Honest note: this is a small, curated evaluation set designed to verify the
pipeline end-to-end. The harness is built to scale — drop in a larger QA set
in `data/qa_evaluation_set.json` and re-run.*

## 🚀 Quick start

### Local

```bash
git clone <your-fork-url>
cd intellidoc-ai-platform
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# Open http://localhost:8000  (UI)  ·  http://localhost:8000/docs  (OpenAPI)
```

Sample documents are preloaded, so you can ask questions immediately.

### Docker

```bash
docker compose up --build
# Open http://localhost:8000
```

### Tests, evaluation, demo

```bash
pip install -r requirements-dev.txt
pytest -q                 # 16 tests
python scripts/evaluate.py  # writes metrics.json
python scripts/demo.py      # end-to-end API demo
```

## 🔌 API examples (real output)

**Ask a question**

```bash
curl -X POST localhost:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How many days of paid annual leave do employees receive?"}'
```

```json
{
  "question": "How many days of paid annual leave do employees receive?",
  "answer": "Employees are entitled to 25 days of paid annual leave plus public holidays in their country of residence.",
  "confidence": 0.3052,
  "citations": [
    {
      "document_title": "Remote Work Policy",
      "chunk_index": 2,
      "score": 0.3052,
      "excerpt": "Employees are entitled to 25 days of paid annual leave plus..."
    }
  ]
}
```

**Add a document**

```bash
curl -X POST localhost:8000/api/documents \
  -H 'Content-Type: application/json' \
  -d '{"title": "My Notes", "text": "At least fifty characters of document text..."}'
```

**Upload a PDF / text file**

```bash
curl -X POST localhost:8000/api/documents/upload -F file=@report.pdf
```

**Analyse text**

```bash
curl -X POST localhost:8000/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"text": "Long text to summarise and analyse..."}'
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web UI |
| `/health` | GET | Service + index stats |
| `/api/documents` | GET / POST | List / add documents |
| `/api/documents/upload` | POST | Upload `.txt` / `.md` / `.pdf` |
| `/api/documents/{id}` | GET / DELETE | Fetch / remove a document |
| `/api/documents/{id}/analysis` | GET | Summary, keywords, sentiment, stats |
| `/api/ask` | POST | Cited question answering |
| `/api/search` | POST | Raw chunk retrieval |
| `/api/analyze` | POST | Analyse arbitrary text |
| `/api/stats` | GET | Index statistics |

## 🛠️ Tech stack

- **Backend:** Python 3.12, FastAPI, Pydantic validation, Uvicorn
- **AI/ML:** scikit-learn TF-IDF (1–2 grams, sublinear TF), cosine similarity,
  extractive summarisation, lexicon sentiment
- **Frontend:** Vanilla HTML/CSS/JS (no build step), responsive dark UI
- **Documents:** pypdf text extraction
- **DevOps:** Docker, docker-compose, healthcheck
- **Quality:** pytest (16 tests), typed + docstringed modules, structured logging

## 📁 Project structure

```
intellidoc-ai-platform/
├── app/
│   ├── main.py               # FastAPI routes, sample preload, UI serving
│   ├── models.py             # Pydantic schemas + validation
│   ├── services/
│   │   ├── text.py           # Sentence splitting, overlapping chunking
│   │   ├── retrieval.py      # TF-IDF index, search, cited answers
│   │   ├── analysis.py       # Summary, keywords, sentiment, stats
│   │   └── store.py          # Document store + index ownership
│   └── static/               # index.html · style.css · app.js
├── data/
│   ├── sample_documents/     # 3 preloaded documents
│   └── qa_evaluation_set.json
├── scripts/
│   ├── evaluate.py           # QA evaluation → metrics.json
│   └── demo.py               # End-to-end demo
├── tests/                    # 16 pytest tests (services + API)
├── Dockerfile · docker-compose.yml
└── metrics.json              # Real evaluation output
```

## 🗺️ Roadmap

- [ ] Dense embeddings (sentence-transformers) + FAISS vector store
- [ ] Optional LLM answer generation (OpenAI / Ollama) over retrieved chunks
- [ ] Persistent storage (PostgreSQL + pgvector) and user accounts
- [ ] Streaming answers and conversation history
- [ ] OCR for scanned PDFs, DOCX support
- [ ] CI with GitHub Actions (tests + lint on every push)

## 📄 License

MIT — see [LICENSE](LICENSE).
