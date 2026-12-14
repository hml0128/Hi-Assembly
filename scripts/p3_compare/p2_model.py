"""P2 turnover comparator for one concept's already masked, ±10-token windows.

One occurrence is one vote. The gate uses pooled out-of-fold accuracy, with
every occurrence of a speaker in a single validation fold. After the gate the
primary model is refit on all pre-turnover rows. The additional cross-fitted
transfer prediction excludes each returning speaker's training occurrences.
"""
from __future__ import annotations

from hashlib import sha256

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits


SEED = 170510
FOLDS = 5
MIN_ACCURACY = 0.55
_METRICS = ("accuracy", "committee_accuracy", "majority_accuracy", "balanced_accuracy", "auc")


def _labels(rows):
    labels = []
    for row in rows:
        if row["camp"] not in ("con", "dem"):
            raise ValueError("Only con and dem rows are supported")
        if not all(isinstance(row[k], str) and row[k] for k in ("speaker", "stratum")):
            raise ValueError("Expected a nonempty speaker ID and stratum")
        tokens = row["tokens"]
        if not isinstance(tokens, (list, tuple)) or not all(isinstance(t, str) for t in tokens):
            raise ValueError("Expected tokenized context")
        labels.append(row["camp"] == "con")
    return np.asarray(labels, dtype=np.int8)


def _rank(speaker):
    return int(sha256(f"{SEED}:{speaker}".encode()).hexdigest(), 16)


def _splits(pre, y):
    # Use only pre-period groups. The hash sets a fixed tie order independent
    # of speaker ID ordering. A speaker changing camps is still a single group.
    groups = np.array([_rank(r["speaker"]) for r in pre], dtype=object)
    if any(len(set(groups[y == label])) < FOLDS for label in (0, 1)):
        return []
    splits = list(StratifiedGroupKFold(FOLDS).split(np.zeros(len(y)), y, groups))
    if any(not len(val) or len(set(y[train])) != 2 for train, val in splits):
        return []
    return splits


def _committee(row):
    # Exactly one entry per occurrence, so each stratum is a one-hot column.
    yield "c:" + row["stratum"]


def _features(row):
    yield from _committee(row)
    # Separate namespaces preserve a term even if it names a stratum. Using a
    # callable analyzer keeps single-character tokens and raw multiplicities.
    for term in row["tokens"]:
        yield "w:" + term


def _fit(train, y, analyzer):
    vec = CountVectorizer(analyzer=analyzer, dtype=np.float64)
    x = vec.fit_transform(train)
    # L2 is the default for liblinear across supported sklearn versions.
    model = LogisticRegression(C=1.0, solver="liblinear", random_state=SEED, max_iter=1000)
    model.fit(x, y)
    return vec, model


def _margins(fitted, test):
    vec, model = fitted
    return model.decision_function(vec.transform(test))


def _predict(train, y, test):
    model = _fit(train, y, _features)
    scores = _margins(model, test)
    committee = _margins(_fit(train, y, _committee), test) > 0
    majority = y.sum() * 2 > len(y)  # ties predict dem, just like margin == 0
    return model, scores, committee, majority


def _metrics(prefix, y, scores, committee, majority):
    if not np.all(np.isfinite(scores)):
        raise ValueError("Missing or non-finite prediction")
    predicted = scores > 0
    return {
        prefix + "_accuracy": float(np.mean(y == predicted)),
        prefix + "_committee_accuracy": float(np.mean(y == committee)),
        prefix + "_majority_accuracy": float(np.mean(y == majority)),
        prefix + "_balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        prefix + "_auc": float(roc_auc_score(y, scores)),
    }


def _unseen_accuracy(post, y, held_out, models):
    # For new speakers a pre model cannot know their ID. Assign one of the
    # five held-out models without using their post-period affiliation.
    groups = [[] for _ in models]
    for i, row in enumerate(post):
        speaker = row["speaker"]
        fold = held_out[speaker] if speaker in held_out else _rank(speaker) % FOLDS
        groups[fold].append(i)
    scores = np.full(len(post), np.nan)
    for model, indices in zip(models, groups, strict=True):
        if indices:
            scores[indices] = _margins(model, [post[i] for i in indices])
    if not np.all(np.isfinite(scores)):
        raise ValueError("Incomplete post-period cross-fitting")
    return float(np.mean(y == (scores > 0)))


def fit_word(rows):
    """Return flat, JSON-safe estimates for one concept and one turnover.

    'passed' concerns the pre-period gate alone. Use only non-null 'reversed'
    values for the contingency table. Missing classes never become coin flips.
    No post-period text, labels or speakers enter the pre-period gate.
    """
    pre, post = [], []
    for row in rows:
        if row["period"] not in ("pre", "post"):
            raise ValueError("Expected pre or post period")
        (pre if row["period"] == "pre" else post).append(row)
    result = {f"{p}_{m}": None for p in ("pre", "post") for m in _METRICS}
    result.update(passed=False, reversed=None, post_unseen_accuracy=None, reason=None, folds=0)
    y = _labels(pre)
    splits = _splits(pre, y)
    if not splits:
        result["reason"] = "insufficient_pre_groups"
        return result
    result["folds"] = len(splits)
    scores = np.full(len(pre), np.nan)
    committee = np.empty(len(pre), dtype=bool)
    majority = np.empty(len(pre), dtype=bool)
    held_out, models = {}, []
    with threadpool_limits(limits=1):
        for k, (tr, val) in enumerate(splits):
            train, valid = [pre[i] for i in tr], [pre[i] for i in val]
            model, scores[val], committee[val], majority[val] = _predict(train, y[tr], valid)
            models.append(model)
            held_out.update((row["speaker"], k) for row in valid)
        result.update(_metrics("pre", y, scores, committee, majority))
        if result["pre_accuracy"] < MIN_ACCURACY:
            result["reason"] = "below_pre_threshold"
            return result
        result["passed"] = True
        z = _labels(post)
        if len(set(z)) < 2:
            result["reason"] = "insufficient_post_classes"
            return result
        _, scores, committee, majority = _predict(pre, y, post)
        result.update(_metrics("post", z, scores, committee, majority))
        result["reversed"] = result["post_accuracy"] < 0.5
        result["post_unseen_accuracy"] = _unseen_accuracy(post, z, held_out, models)
    return result
