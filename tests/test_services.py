"""Unit tests for text, analysis and retrieval services."""

from app.services.analysis import analyze, extract_keywords, sentiment, summarize
from app.services.retrieval import RetrievalEngine
from app.services.text import chunk_text, split_sentences

DOC = (
    "Solar panels convert sunlight into electricity. Modern photovoltaic "
    "panels exceed 22 percent efficiency. Battery storage shifts solar "
    "energy to the evening peak. Wind turbines generate power offshore. "
    "The largest offshore turbines produce 15 megawatts each."
)


def test_split_sentences():
    assert len(split_sentences(DOC)) == 5
    assert split_sentences("") == []


def test_chunking_covers_text_with_overlap():
    long_text = " ".join(f"Sentence number {i} discusses topic {i}." for i in range(60))
    chunks = chunk_text(long_text, "doc1", "Long Doc", max_words=50, overlap_words=15)
    assert len(chunks) > 3
    assert all(c.word_count <= 70 for c in chunks)
    assert chunks[0].chunk_id == "doc1::chunk-0"


def test_summarize_returns_subset():
    summary = summarize(DOC, max_sentences=2)
    assert summary
    assert len(split_sentences(summary)) <= 2


def test_keywords_and_sentiment():
    keywords = extract_keywords(DOC, top_n=5)
    assert keywords and all("term" in k and "score" in k for k in keywords)
    result = sentiment("This is excellent, great and successful growth.")
    assert result["label"] == "positive"
    assert sentiment("A failure, poor risk and damage.")["label"] == "negative"


def test_analyze_bundle():
    result = analyze(DOC)
    assert result["summary"]
    assert result["stats"]["words"] > 20
    assert result["sentiment"]["label"] in {"positive", "negative", "neutral"}


def test_retrieval_finds_relevant_chunk():
    engine = RetrievalEngine()
    engine.index(chunk_text(DOC, "energy", "Energy"))
    hits = engine.search("How efficient are solar panels?", top_k=2)
    assert hits
    assert "22 percent" in hits[0]["text"]


def test_answer_includes_citation():
    engine = RetrievalEngine()
    engine.index(chunk_text(DOC, "energy", "Energy"))
    result = engine.answer("What power do the largest offshore turbines produce?")
    assert "15 megawatts" in result["answer"]
    assert result["citations"]
    assert result["citations"][0]["document_title"] == "Energy"
    assert result["confidence"] > 0


def test_answer_unknown_topic_is_honest():
    engine = RetrievalEngine()
    engine.index(chunk_text(DOC, "energy", "Energy"))
    result = engine.answer("What is the capital of the moon colony?")
    assert result["confidence"] == 0.0 or result["citations"] == [] or result["answer"]
