"""Map the classifier margin to estimated accuracy without loading Torch"""

from math import exp

# Preserve v1 calibration for comparisons.
ORIGINAL_CONFIDENCE = (0.126585, 2.965023, 1.625219)
V3_CONFIDENCE = (0.931770547, 2.896865094, -0.088892570)
V5_CONFIDENCE = (0.462072131, 2.891221766, 0.051783757)
V7_CONFIDENCE = (0.838751629, 2.548175088, 0.120153201)
V8_CONFIDENCE = (0.40719924606558355, 3.216127577841824, 0.16683177460333334)
V9_CONFIDENCE = (0.3338270287752133, 2.55181098298513, 0.577750121706226)
V10_CONFIDENCE = (0.3081730739816425, 3.9262573525209565, 0.24105810325864124)
V11_CONFIDENCE = (0.28229985736263596, 4.121677968217356, 0.16525498635965938)
V12_CONFIDENCE = (0.5572048352089146, 3.5465517243937996, 0.1631800615502368)
V13_CONFIDENCE = (0.587987468727466, 3.9377391771444263, 0.06861783094566694)


CONFIDENCE_WEIGHTS = (0.2405286932138785, 3.1573664489135926, 0.6487976385669155)


# Fitted on windows_fit and contextual calibration only. Keep the old curve for replay.
BUNDLED_CONFIDENCE = (0.46256246, 3.19193616, 0.04042507)


def model_confidence(margin, coefficients=CONFIDENCE_WEIGHTS):
    """Estimate correctness separately for useful and distracting predictions."""
    if margin is None:
        return None
    bias, distance, useful = coefficients
    logit = bias + distance * abs(margin) + (useful if margin >= 0 else 0)
    # Avoid implying precise odds or certainty from a small synthetic sample.
    return min(0.95, round(20 / (1 + exp(-logit))) / 20)


def fit_v11_confidence(margin, correct):
    """Calibrate the bundled model without changing the personal training prior."""
    curve = fit_confidence(margin, correct, penalty=0.5)
    curve[1] *= 1.1
    return curve


def fit_confidence(margin, correct, *, prior=None, penalty=1.0):
    """Fit regularized logistic regression on distance and predicted class."""
    import numpy as np

    # Anchor small personal samples to the shipped calibration instead of zero.
    center = np.zeros(3) if prior is None else np.asarray(prior, dtype=float)
    x = np.column_stack((np.ones(len(margin)), abs(margin), margin >= 0))
    weights = center.copy()
    # Newton steps with an L2 penalty keep the fit finite even for perfect groups.
    for _ in range(12):
        probability = 1 / (1 + np.exp(np.clip(-x @ weights, -500, 500)))
        gradient = x.T @ (probability - correct) + penalty * (weights - center)
        curvature = probability * (1 - probability)
        hessian = x.T @ (curvature[:, None] * x) + penalty * np.eye(3)
        weights -= np.linalg.solve(hessian, gradient)
    return weights
