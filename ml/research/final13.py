"""Train the final v13 scoring layer using paired task switches"""

from pathlib import Path

import numpy as np


def contrasts():
    """Each title gets both labels, depending on the active goal."""
    formats = [
        ("{}", "{}"),
        ("Today I need to {}", "{} - Google Search"),
        ("{} before Friday", "Re: {} - Gmail"),
        ("Help me {}", "{}.pdf - Acrobat"),
        ("Next up: {}", "{} | Firefox"),
    ]
    for line in (
        (Path(__file__).resolve().parents[1] / "datasets" / "contrasts13.txt")
        .read_text(encoding="utf8")
        .splitlines()
    ):
        fields = line.split("|")
        if len(fields) != 8:
            raise ValueError(line)
        for task_format, title_format in formats:
            for i in (0, 1, 4, 5):
                for j in (2, 3, 6, 7):
                    yield dict(
                        task=task_format.format(fields[i]),
                        app="Chrome",
                        title=title_format.format(fields[j]),
                        expected="useful" if i // 4 == j // 4 else "distracting",
                    )


def fit(rows, x, generated, z, cal, cx, mode="both"):
    """Fold a three-signal logistic stack back into the existing linear head."""
    from ml.classifier import USEFUL_CUTOFF, V13, decision
    from ml.research.refit_pair import refit
    from ml.research.selection import calibration

    w = np.load(V13)
    keep = np.array(
        [decision(r["app"], r["title"], v, w)[1] is not None for r, v in zip(rows, x, strict=True)]
    )
    old = [r for r, use in zip(rows, keep, strict=True) if use]
    # Stack training rows above the extra task switches
    values = np.vstack([x[keep], z])
    signals = np.column_stack(
        (values[:, :-3] @ w[:-3], values[:, -3], values[:, -2] - 0.55, values[:, -1])
    )
    prior = np.array([1, w[-3], w[-2], w[-1] - USEFUL_CUTOFF + 0.55 * w[-2]])
    columns = {"both": [0, 1, 2, 3], "bge": [0, 2, 3], "pair": [1, 3]}[mode]
    target = np.array([r["expected"] == "useful" for r in old + generated], dtype=float)
    importance = np.r_[np.ones(len(old)), np.full(len(generated), 0.25)]
    # Convert the old margin into approximate log odds before regularization.
    params = np.zeros(4)
    params[columns] = refit(signals[:, columns], target, prior[columns] * 4, 10, importance) / 4
    residual, pair, cosine, bias = params
    weights = w * residual
    weights[-3:] = pair, cosine, bias - 0.55 * cosine + USEFUL_CUTOFF + 0.17
    return weights, calibration(cal, cx, weights)


if __name__ == "__main__":
    from ml.classifier import HEAD, V13
    from ml.confidence import CONFIDENCE_WEIGHTS
    from ml.research.selection import DEV, datasets, encode_rows, read

    dev, generated, cal = datasets(DEV), list(contrasts()), read("windows_fit")
    x = encode_rows("bge", dev + generated + cal, False, tuned=True, head=V13)
    weights, curve = fit(dev, x[: len(dev)], generated, x[len(dev) : -len(cal)], cal, x[-len(cal) :])
    np.testing.assert_allclose(weights, np.load(HEAD), atol=1e-5)
    np.testing.assert_allclose(curve, CONFIDENCE_WEIGHTS, atol=1e-5)
    print("Verified final v13 weights and calibration.")

    from ml.research.selection import evaluate, show

    test = read("blind13b")
    tx = encode_rows("bge", test, False, tuned=True, head=V13)
    for mode in ("bge", "pair", "both"):
        w, c = fit(dev, x[: len(dev)], generated, x[len(dev) : -len(cal)], cal, x[-len(cal) :], mode)
        show(mode, evaluate(test, tx, w, c))
