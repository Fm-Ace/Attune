"""Eligibility, held-out comparisons and task-level uncertainty for local training."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from ml.policy import CALIBRATION_ROWS, FIT_ROWS, MIN_PER_CLASS, MIN_TASKS, TEST_ROWS

LABELS = ("useful", "distracting", "neutral")


class Blocked(ValueError):
    """A user-visible reason why an experiment cannot proceed."""


def require(condition, reason):
    if not condition:
        raise Blocked(reason)


def normalize(text):
    return " ".join(text.casefold().split())


@dataclass(frozen=True)
class Example:
    id: int
    day: int
    reviewed: int
    app: str
    title: str
    task: str
    label: str
    blind: bool
    used: bool

    @property
    def key(self):
        return tuple(map(normalize, (self.app, self.title, self.task)))


def snapshot(db):
    """One consistent read. Only current explicit reviews can become targets."""
    rows = db.execute("""
        SELECT a.id,CAST(a.start_time/86400 AS INTEGER),unixepoch(r.reviewed_at)/86400,
            a.app,a.title,a.task_context,r.label,s.answer=r.id,
            EXISTS(SELECT 1 FROM run_examples e WHERE e.activity_id=a.id AND split!='fit')
        FROM activity_log a JOIN activity_reviews r ON a.id=r.activity_id
        LEFT JOIN review_samples s ON s.activity_id=a.id
        WHERE r.id=(SELECT MAX(id) FROM activity_reviews WHERE activity_id=a.id)
          AND a.idle=0 AND trim(a.title)<>'' AND trim(a.task_context)<>''
        ORDER BY a.start_time,a.id""")
    return [Example(*row) for row in rows]


def split(rows):
    """Keep repeated windows, tasks and titles from leaking across time boundaries."""
    days = sorted({r.day for r in rows})
    require(len(days) >= 5, f"Need five reviewed days. Have {len(days)}.")
    # Reserve more of a short history for independent testing. Preserve the
    # original 60/20/20 split once the history supports a full-size comparison.
    fit_end = 3 if len(rows) >= 400 and len(days) >= 17 else 2
    cal, test = days[len(days) * fit_end // 5], days[len(days) * (fit_end + 1) // 5]
    labels = defaultdict(set)
    for row in rows:
        labels[row.key].add(row.label)
    groups = {"fit": [], "calibration": [], "test": []}
    tasks, titles, seen = set(), set(), set()
    for name, start, end in (
        ("test", test, float("inf")),
        ("calibration", cal, test),
        ("fit", days[0], cal),
    ):
        for row in reversed(rows):
            if not start <= row.day < end or row.reviewed >= end:
                continue
            # A past holdout can become training data in a later run but never
            # count twice as independent evidence for a model change.
            if name != "fit" and (not row.blind or row.used):
                continue
            key = row.key
            if len(labels[key]) != 1 or key in seen or key[1] in titles or key[2] in tasks:
                continue
            seen.add(key)
            groups[name].append(row)
        tasks.update(normalize(r.task) for r in groups[name])
        titles.update(normalize(r.title) for r in groups[name])
    return groups


def check_counts(groups):
    """Apply minimums after rule filtering, deduplication and overlap removal."""
    for name, minimum, days, per_class in (
        ("fit", FIT_ROWS, 2, MIN_PER_CLASS),
        ("calibration", CALIBRATION_ROWS, 1, 2),
        ("test", TEST_ROWS, 2, MIN_PER_CLASS),
    ):
        rows = groups[name]
        counts = Counter(r.label for r in rows)
        require(len(rows) >= minimum, f"{name}: {len(rows)}/{minimum} eligible examples.")
        require(len({r.day for r in rows}) >= days, f"{name} needs {days} days.")
        require(
            min(counts[label] for label in LABELS[:2]) >= per_class,
            f"{name} needs {per_class} examples of each binary class.",
        )
    require(
        len({normalize(r.task) for r in groups["test"]}) >= MIN_TASKS, f"Need {MIN_TASKS} test tasks."
    )


def macro_f1(matrix):
    """Average F1 over classes present in the truth, including neutral when present."""
    actual = matrix.sum(axis=-1)
    denom = actual + matrix.sum(axis=-2)
    scores = 2 * np.diagonal(matrix, axis1=-2, axis2=-1) / np.maximum(denom, 1)
    return scores.sum(axis=-1) / np.maximum((actual > 0).sum(axis=-1), 1)


def metrics(rows, predictions):
    """Return serializable aggregate metrics. No task or title text leaves memory."""
    matrix = np.zeros((3, 3), dtype=int)
    errors = []
    bins = Counter()
    for row, (guess, confidence) in zip(rows, predictions, strict=True):
        matrix[LABELS.index(row.label), LABELS.index(guess)] += 1
        if confidence is not None:
            error = confidence - int(row.label == guess)
            errors.append(error**2)
            bins[int(confidence * 10)] += error
    require(errors and matrix[0].sum() and matrix[1].sum(), "Need both classes and scored rows.")
    return dict(
        matrix=matrix.tolist(),
        f1=float(macro_f1(matrix)),
        flagged=float(matrix[0, 1] / matrix[0].sum()),
        recall=float(matrix[1, 1] / matrix[1].sum()),
        neutral_errors=int(matrix[2, :2].sum() + matrix[:2, 2].sum()),
        brier=sum(errors) / len(errors),
        ece=sum(map(abs, bins.values())) / len(errors),
    )


def lower_bound(rows, candidate, active):
    """Resample whole tasks together, preserving correlated decisions within each task."""
    tasks = defaultdict(lambda: np.zeros((2, 3, 3), dtype=int))
    for row, new, old in zip(rows, candidate, active, strict=True):
        for i, guess in enumerate((new, old)):
            tasks[normalize(row.task)][i, LABELS.index(row.label), LABELS.index(guess[0])] += 1
    blocks = np.stack(list(tasks.values()))
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(40):
        indices = rng.integers(len(tasks), size=(50, len(tasks)))
        scores = macro_f1(blocks[indices].sum(axis=1))
        deltas.extend(scores[:, 0] - scores[:, 1])
    return float(np.quantile(deltas, 0.025))


def regressions(new, old):
    """Use the same criteria and explanations for evaluation, trials and monitoring."""
    checks = [
        (new["f1"] < old["f1"], "lower F1"),
        (new["flagged"] > old["flagged"], "more useful work flagged"),
        (new["recall"] < old["recall"], "more missed distractions"),
        (new["neutral_errors"] > old["neutral_errors"], "more neutral errors"),
        (new["brier"] > old["brier"], "higher probability error"),
        (new["ece"] > 0.05 + 1e-12, f"calibration error {new['ece']:.1%} exceeds 5%"),
    ]
    return [message for failed, message in checks if failed]


def replay(db, rows, predictions):
    """Replay exact-match overrides available strictly before each test window."""
    personal = {}
    history = iter(
        db.execute("""SELECT unixepoch(r.reviewed_at),a.app,a.title,a.task_context,r.label
        FROM activity_reviews r JOIN activity_log a ON a.id=r.activity_id
        ORDER BY r.reviewed_at,r.id""")
    )
    review = next(history, None)
    hits = correct = 0
    times = dict(
        db.execute(
            "SELECT id,start_time FROM activity_log WHERE id IN (SELECT activity_id FROM review_samples)"
        )
    )
    for row, (guess, _) in sorted(
        zip(rows, predictions, strict=True), key=lambda pair: times[pair[0].id]
    ):
        while review and review[0] < times[row.id]:
            personal[tuple(review[1:4])] = review[4]
            review = next(history, None)
        key = row.app, row.title, row.task
        hits += key in personal
        correct += personal.get(key, guess) == row.label
    return {"memory_matches": hits, "correct": correct, "total": len(rows)}
