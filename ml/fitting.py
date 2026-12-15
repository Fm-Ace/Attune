"""Numerical routines shared by offline experiments and idle retraining."""

import numpy as np

from ml.confidence import CONFIDENCE_WEIGHTS, fit_confidence
from ml.policy import FIT_ROWS


def ridge(x, targets, penalty):
    """Solve in sample space. There are usually far fewer windows than features."""
    if penalty <= 0 or not np.isfinite(penalty):
        raise ValueError("The ridge penalty must be positive and finite.")
    return x.T @ np.linalg.solve(x @ x.T + penalty * np.eye(len(x)), targets)


def adjust(base, x, useful, *, penalty=None):
    """Anchor small updates to the bundled head. Recover the original penalty at 108 rows."""
    if penalty is None:
        penalty = max(10.0, 200.0 * (FIT_ROWS / len(x)) ** 2)
    targets = np.where(useful, 1.0, -1.0)
    return base + ridge(x, targets - x @ base, penalty)


def calibrate_local(margins, correct):
    """Shrink the three coefficients toward the shipped fit instead of fitting from scratch."""
    # Preserve full-history behavior once the old minimum is met.
    if len(margins) >= 100:
        return fit_confidence(margins, correct)
    return fit_confidence(margins, correct, prior=CONFIDENCE_WEIGHTS, penalty=20.0)
