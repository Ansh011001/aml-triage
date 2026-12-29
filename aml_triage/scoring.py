"""Risk scorer, per-alert reasons, and the fixed-recall threshold."""
# For fingerprinting the saved model file.
import hashlib

# joblib saves and loads trained models.
import joblib
# numpy for arrays.
import numpy as np
# The beta distribution gives the exact Clopper-Pearson confidence bounds.
from scipy.stats import beta
# The gradient boosting model.
from sklearn.ensemble import HistGradientBoostingClassifier

# Shared settings (recall target, confidence, folders).
from . import config as C
# Plain-English feature names, for the reasons.
from .features import LABELS


def train(X, y, seed=0):
    """Train a gradient-boosted tree model on features X and labels y."""
    # 400 small trees, each learning a little (learning_rate 0.05) from the last one's mistakes.
    # max_leaf_nodes keeps each tree small; l2_regularization stops it memorising noise.
    # class_weight="balanced" makes the rare true cases count more; random_state makes training repeatable.
    model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, class_weight="balanced", random_state=seed)
    # Learn from the data.
    model.fit(X, y)
    # Hand back the trained model.
    return model


def save(model, cols, medians, name="scorer_v1"):
    """Save the model with its feature order and training medians. Returns the path and the file's hash."""
    # Make sure the models folder exists.
    C.MODELS.mkdir(parents=True, exist_ok=True)
    # The file path, for example models/scorer_v1.joblib.
    path = C.MODELS / f"{name}.joblib"
    # Save the model, the exact column order, and the medians used for reasons.
    joblib.dump({"model": model, "cols": cols, "medians": medians}, path)
    # Fingerprint the saved file, so the audit log can prove which exact model made each decision.
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    """Load a saved model."""
    return joblib.load(path)


def contributions(art, x_row):
    """Reasons for one score: how much the score moves when each feature is reset to a typical value."""
    # Unpack the saved model, its feature order, and the training medians.
    model, cols, med = art["model"], art["cols"], art["medians"]
    # The alert's actual score.
    base = model.predict_proba(x_row.reshape(1, -1))[0, 1]
    # Make one copy of the alert per feature.
    rows = np.repeat(x_row.reshape(1, -1), len(cols), axis=0)
    # In copy number j, replace feature j with its typical (median) value.
    for j in range(len(cols)):
        rows[j, j] = med[j]
    # Score all the copies at once.
    alt = model.predict_proba(rows)[:, 1]
    # For each feature: its value, and how much the score dropped when it was made typical.
    out = [{"feature": c, "label": LABELS.get(c, c), "value": float(x_row[j]), "delta": float(base - alt[j])}
           for j, c in enumerate(cols)]
    # Biggest effects first (up or down).
    return sorted(out, key=lambda d: -abs(d["delta"]))


def recall_lower_bound(caught, total, conf=C.CONFIDENCE):
    """Worst plausible recall (one-sided Clopper-Pearson bound) after catching `caught` of `total`."""
    # Nothing caught, or nothing to catch: the bound is 0.
    if total == 0 or caught == 0:
        return 0.0
    # The exact lower bound comes from the beta distribution.
    return float(beta.ppf(1 - conf, caught, total - caught + 1))


def recall_interval(caught, total, conf=0.95):
    """Two-sided 95% confidence interval for recall, for reporting results."""
    # Half the leftover probability goes on each side.
    a = (1 - conf) / 2
    # Lower end (0 if nothing was caught).
    lo = 0.0 if caught == 0 else beta.ppf(a, caught, total - caught + 1)
    # Upper end (1 if everything was caught).
    hi = 1.0 if caught == total else beta.ppf(1 - a, caught + 1, total - caught)
    return float(lo), float(hi)


def pick_threshold(scores, labels, target=C.RECALL_TARGET, conf=C.CONFIDENCE):
    """Highest threshold whose recall lower bound still meets the target.
    Alerts at or above it go to review; below it, closure is recommended."""
    # The scores of the true cases, from lowest to highest.
    pos = np.sort(scores[labels == 1])
    # How many true cases there are.
    n = len(pos)
    # Start from 0, which sends everything to review: always safe.
    best = 0.0
    # Try raising the threshold to each true case's score in turn.
    for k in range(n):
        # A threshold at pos[k] keeps pos[k] and everything above it: n - k true cases caught.
        caught = n - k
        # If the worst plausible recall is still at least 98%, this threshold is allowed.
        if recall_lower_bound(caught, n, conf) >= target:
            best = float(pos[k])
        # The first time it fails, stop: any higher threshold would fail too.
        else:
            break
    # The highest safe threshold.
    return best