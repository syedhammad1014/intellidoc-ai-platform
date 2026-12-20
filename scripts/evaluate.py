"""Evaluate retrieval + answer quality on the bundled QA set.

Metrics (reported honestly, computed from real runs):
- retrieval_accuracy@1 / @3: expected document is the top / in top-3 hits
- answer_term_recall: fraction of expected terms present in the answer
- mean_confidence: average top-chunk cosine score

Usage: python scripts/evaluate.py
Writes metrics.json in the project root.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services.store import DocumentStore  # noqa: E402


def main() -> dict:
    store = DocumentStore()
    sample_dir = ROOT / "data" / "sample_documents"
    for path in sorted(sample_dir.glob("*.txt")):
        store.add(
            title=path.stem.replace("_", " ").title(),
            text=path.read_text(encoding="utf-8"),
            source=f"sample:{path.name}",
        )

    qa_set = json.loads((ROOT / "data" / "qa_evaluation_set.json").read_text())
    rows = []
    for item in qa_set:
        hits = store.engine.search(item["question"], top_k=3)
        result = store.engine.answer(item["question"], top_k=3)
        hit_titles = [h["document_title"] for h in hits]
        answer_lower = result["answer"].lower()
        term_hits = [
            term for term in item["expected_terms"] if term.lower() in answer_lower
        ]
        rows.append(
            {
                "question": item["question"],
                "expected_document": item["expected_document"],
                "retrieved_documents": hit_titles,
                "hit_at_1": bool(hit_titles and hit_titles[0] == item["expected_document"]),
                "hit_at_3": item["expected_document"] in hit_titles,
                "answer": result["answer"],
                "confidence": result["confidence"],
                "term_recall": round(len(term_hits) / len(item["expected_terms"]), 4),
            }
        )

    n = len(rows)
    metrics = {
        "questions": n,
        "documents_indexed": store.stats()["documents"],
        "chunks_indexed": store.stats()["chunks"],
        "retrieval_accuracy_at_1": round(sum(r["hit_at_1"] for r in rows) / n, 4),
        "retrieval_accuracy_at_3": round(sum(r["hit_at_3"] for r in rows) / n, 4),
        "mean_answer_term_recall": round(sum(r["term_recall"] for r in rows) / n, 4),
        "mean_confidence": round(sum(r["confidence"] for r in rows) / n, 4),
        "details": rows,
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "details"}, indent=2))
    for row in rows:
        mark = "PASS" if row["hit_at_1"] else "MISS"
        print(f"[{mark}] {row['question']} -> {row['retrieved_documents'][:1]}")
    return metrics


if __name__ == "__main__":
    main()
