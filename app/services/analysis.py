"""Document analysis: extractive summary, keywords, sentiment, statistics."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import reading_time_minutes, split_sentences, word_count

_POSITIVE = {
    "excellent", "great", "good", "success", "successful", "improve", "improved",
    "growth", "benefit", "benefits", "effective", "efficient", "innovative",
    "strong", "best", "achieve", "achieved", "opportunity", "positive",
    "advance", "advanced", "powerful", "reliable", "accurate", "fast",
}
_NEGATIVE = {
    "poor", "bad", "fail", "failure", "risk", "risks", "problem", "problems",
    "difficult", "challenge", "challenges", "loss", "decline", "error",
    "errors", "weak", "slow", "expensive", "harm", "damage", "negative",
    "concern", "concerns", "limitation", "limitations", "threat",
}


def summarize(text: str, max_sentences: int = 3) -> str:
    """Extractive summary: rank sentences by TF-IDF centrality."""
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return " ".join(sentences)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(sentences)
    # Centrality = mean similarity to all other sentences.
    similarity = (matrix @ matrix.T).toarray()
    np.fill_diagonal(similarity, 0.0)
    scores = similarity.mean(axis=1)
    # Mild position bonus: lead sentences usually carry the topic.
    scores = scores + np.linspace(0.05, 0.0, len(sentences))
    top = sorted(np.argsort(scores)[::-1][:max_sentences].tolist())
    return " ".join(sentences[i] for i in top)


def extract_keywords(text: str, top_n: int = 10) -> list[dict]:
    """Top TF-IDF terms (unigrams + bigrams) with normalised scores."""
    sentences = split_sentences(text)
    if not sentences:
        return []
    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), max_features=500
    )
    try:
        matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return []
    scores = np.asarray(matrix.sum(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    order = np.argsort(scores)[::-1]
    keywords: list[dict] = []
    seen: set[str] = set()
    def stem(word: str) -> str:
        return word[:-1] if word.endswith("s") and len(word) > 3 else word

    for idx in order:
        term = terms[idx]
        parts = {stem(part) for part in term.split()}
        # Skip bigrams repeating chosen unigrams and singular/plural dupes.
        if parts & seen:
            continue
        seen.update(parts)
        keywords.append(
            {"term": term, "score": round(float(scores[idx] / scores.max()), 4)}
        )
        if len(keywords) >= top_n:
            break
    return keywords


def sentiment(text: str) -> dict:
    """Transparent lexicon sentiment with matched-word evidence."""
    words = re.findall(r"[a-z']+", text.lower())
    counts = Counter(words)
    pos = sum(counts[w] for w in _POSITIVE if w in counts)
    neg = sum(counts[w] for w in _NEGATIVE if w in counts)
    total = pos + neg
    score = round((pos - neg) / total, 4) if total else 0.0
    label = "positive" if score > 0.15 else "negative" if score < -0.15 else "neutral"
    return {
        "label": label,
        "score": score,
        "positive_hits": pos,
        "negative_hits": neg,
    }


def document_stats(text: str) -> dict:
    sentences = split_sentences(text)
    words = word_count(text)
    return {
        "characters": len(text),
        "words": words,
        "sentences": len(sentences),
        "avg_sentence_length": round(words / len(sentences), 2) if sentences else 0.0,
        "reading_time_minutes": reading_time_minutes(text),
    }


def analyze(text: str, summary_sentences: int = 3, keyword_count: int = 10) -> dict:
    """Full analysis bundle used by the API and UI."""
    return {
        "summary": summarize(text, summary_sentences),
        "keywords": extract_keywords(text, keyword_count),
        "sentiment": sentiment(text),
        "stats": document_stats(text),
    }
