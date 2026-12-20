"""End-to-end demo through the real API (TestClient, no server needed).

Usage: python scripts/demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


def main() -> None:
    client = TestClient(app)
    print("== Health ==")
    print(json.dumps(client.get("/health").json(), indent=2))

    questions = [
        "What is retrieval augmented generation and why does it reduce hallucination?",
        "How many days of paid annual leave do employees receive?",
        "What conversion efficiency do modern solar panels achieve?",
    ]
    for question in questions:
        print(f"\n== Q: {question} ==")
        data = client.post("/api/ask", json={"question": question}).json()
        print(f"A: {data['answer']}")
        print(f"Confidence: {data['confidence']}")
        for citation in data["citations"]:
            print(
                f"  ↳ Source: {citation['document_title']} "
                f"(chunk {citation['chunk_index'] + 1}, score {citation['score']})"
            )

    print("\n== Analysis demo ==")
    sample = (ROOT / "data/sample_documents/artificial_intelligence_overview.txt").read_text()
    analysis = client.post("/api/analyze", json={"text": sample}).json()
    print("Summary:", analysis["summary"])
    print("Keywords:", ", ".join(k["term"] for k in analysis["keywords"][:8]))
    print("Sentiment:", analysis["sentiment"])
    print("Stats:", analysis["stats"])


if __name__ == "__main__":
    main()
