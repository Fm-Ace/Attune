"""Fit portable scoring layers and an independent probability calibration model."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml.classifier import HEAD, V13, USEFUL_CUTOFF
from .corpus import BINARY, weights
from .features import encode, lexical

CANDIDATES = ("overlap", "tfidf", "v13", "raw", "clean", "pair", "context", "fusion", "small",
              "l12", "l12-head", "modern", "deberta", "teacher", "reranker", "float", "int8",
              "int8-bge", "int8-pair")
FIXED = {"v13", "raw", "clean", "float", "int8", "int8-bge", "int8-pair"}


def text_features(vectorizers, rows):
    """Compare each goal with its title using the same training vocabulary."""
    columns = []
    for vectorizer in vectorizers:
        a = vectorizer.transform(r["task"] for r in rows)
        b = vectorizer.transform(r["title"] for r in rows)
        columns.append(a.multiply(b).sum(axis=1).A1)
    return np.column_stack(columns)


def signals(name, rows, vocabulary):
    if name == "overlap":
        return lexical(rows)
    if name == "tfidf":
        return text_features(vocabulary, rows)
    if name in ("context", "fusion"):
        # Compare the same title against the goal with and without the application
        app = [dict(r, title=r["app"].lower().removesuffix(".exe") + " | " + r["title"]) for r in rows]
        x = np.column_stack([encode("pair", rows), encode("pair", app), lexical(rows)])
        if name == "fusion":
            return np.column_stack([margins("clean", rows, {}), x])
        return x
    if name == "small":
        values = encode(name, rows)
        return np.column_stack([values[:, 0], encode("pair", rows), lexical(rows)])
    return encode(name, rows)


def fit(name, rows):
    if name in FIXED:
        return {}
    if name == "fusion":
        # The bundled head already saw legacy training rows
        rows = [r for r in rows if r["source"] == "contextual_train"]
    vocab = []
    if name == "tfidf":
        texts = [r[k] for r in rows for k in ("task", "title")]
        for mode, span in [("word", (1, 2)), ("char_wb", (3, 5))]:
            vocab.append(TfidfVectorizer(analyzer=mode, ngram_range=span).fit(texts))
    x = signals(name, rows, vocab)
    y = np.array([r["expected"] == "useful" for r in rows])
    w = np.array(weights(rows))
    # Differences between opposing goals teach the head which goal fits a fixed window
    if name in ("context", "fusion", "small", "l12", "l12-head", "modern", "deberta", "teacher", "reranker"):
        indices = {}
        pairs = []
        for i, r in enumerate(rows):
            key = (r["app"].casefold(), r["title"].casefold())
            if (key, not y[i]) in indices:
                pairs.append((i, indices[key, not y[i]]))
            indices[key, y[i]] = i
        if pairs:
            a, b = np.array(pairs).T
            delta = x[a] - x[b]
            center = np.average(x, weights=w, axis=0)
            x = np.vstack([x, center + delta, center - delta])
            y = np.r_[y, y[a], y[b]]
            extra = np.minimum(w[a], w[b]) * .25
            w = np.r_[w, extra, extra]
    scaler = StandardScaler().fit(x, sample_weight=w)
    model = LogisticRegression(C=.02 if x.shape[1] > 50 else 1., max_iter=500)
    model.fit(scaler.transform(x), y, sample_weight=w)
    return dict(vocabulary=vocab, scaler=scaler, model=model)


def margins(name, rows, fitted):
    if name in ("float", "int8", "int8-bge", "int8-pair"):
        from .onnx_model import predict
        return predict(rows, name in ("int8", "int8-bge"), pair_quantized=name in ("int8", "int8-pair"))
    if name in ("v13", "raw", "clean"):
        w = np.load(V13 if name == "v13" else HEAD)
        base, cosine = encode("combined", rows).T
        pair = encode("pair", rows)[:, 0]
        if name == "v13":
            # Both heads share encoders and their embedding weights are proportional
            tuned = np.load(HEAD)
            scale = w[:-3] @ tuned[:-3] / (tuned[:-3] @ tuned[:-3])
            np.testing.assert_allclose(w[:-3], tuned[:-3] * scale, atol=1e-6)
            base = base * scale
        return base + w[-3] * pair + w[-2] * cosine + w[-1] - USEFUL_CUTOFF
    x = signals(name, rows, fitted["vocabulary"])
    return fitted["model"].decision_function(fitted["scaler"].transform(x))


def calibrate(rows, scores):
    """Estimate correctness from distance and side without moving the decision boundary."""
    keep = np.array([r["expected"] in BINARY for r in rows])
    truth = np.array([r["expected"] == "useful" for r in rows])
    x = np.column_stack([np.abs(scores), scores >= 0])
    return LogisticRegression().fit(x[keep], ((scores >= 0) == truth)[keep])
