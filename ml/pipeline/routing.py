"""Evaluate an optional neutral and review gate separately from the binary ranker."""
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ml.classifier import NAVIGATION
from .corpus import BINARY


def text(r):
    app = r["app"].casefold().removesuffix(".exe")
    return f"app_{app} {r['title']}"


def fit_gate(rows):
    # Only the training split supplies vocabulary and labels
    gate = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2),
                         LogisticRegression(class_weight="balanced", max_iter=300, C=4))
    labels = ["binary" if r["expected"] in BINARY else r["expected"] for r in rows]
    return gate.fit([text(r) for r in rows], labels)


def routed(gate, rows):
    guesses = gate.predict([text(r) for r in rows])
    for r, guess in zip(rows, guesses):
        if NAVIGATION.fullmatch(r["title"].strip()):
            yield "neutral"
        else:
            yield str(guess)


def evaluate_gate(rows, routes):
    counts = Counter()
    for r, guess in zip(rows, routes, strict=True):
        actual = "binary" if r["expected"] in BINARY else r["expected"]
        counts[f"{actual}_as_{guess}"] += 1
    return dict(counts)
