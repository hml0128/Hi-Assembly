"""Speaker-level cross-fitting and transfer for a single word and a single turnover.

Only pre-turnover texts train each classifier. No camp, date, ID or committee
is part of the text representation. Positive = conservative in every period.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC

from .stance_features import split_cues

CAMPS = ("democratic", "conservative")
MODELS = ("majority", "frequency", "logit", "svm", "cues", "without_cues")
SEED = 170510
BOOTSTRAPS = 1000


def key(r):
    return r["conf"], r["seq"], r["term"]


def one_per_speech(contexts):
    """Frequency uses all mentions; the lexical models always use the first window."""
    first = {}
    counts = Counter()
    for r in contexts:
        k = key(r)
        counts[k] += 1
        if k not in first or first[k]["index"] > r["index"]:
            first[k] = r
    return [dict(r, mentions=counts[k]) for k, r in first.items()]


def period(date, year):
    if f"{year-1}-05-10" <= date < f"{year+1}-05-10":
        return "pre" if date < f"{year}-05-10" else "post"
    return None


def _label(r):
    return CAMPS.index(r["camp"])


def _identity(tokens):
    return tokens


def _weights(rows):
    """Give each training camp 1/2 of total mass, uniform within camp by speaker."""
    counts = Counter(r["speaker"] for r in rows)
    labels = {r["speaker"]: _label(r) for r in rows}
    speakers = Counter(labels.values())
    return np.array([len(rows) / (2 * speakers[_label(r)] * counts[r["speaker"]])
                     for r in rows])


def _features(rows, model):
    if model in ("cues", "without_cues"):
        part = 0 if model == "cues" else 1
        return [split_cues(r["tokens"])[part] for r in rows]
    return [r["tokens"] for r in rows]


def predict(train, test, model):
    """Return signed margins. An empty vocabulary has no discrimination."""
    if model not in MODELS:
        raise ValueError(model)
    if not test:
        return np.array([])
    labels = {r["speaker"]: _label(r) for r in train}
    if len(set(labels.values())) < 2:
        raise ValueError("Need training speakers in both camps")
    if model == "majority":
        return np.full(len(test), 1.0 if sum(labels.values()) > len(labels) / 2 else -1.0)
    if model == "frequency":
        def density(rows):
            return np.array([[100 * r["mentions"] / max(1, r["total_tokens"])] for r in rows])
        x, z = density(train), density(test)
    else:
        tokens = _features(train, model)
        if not any(tokens):
            return np.zeros(len(test))
        vectorizer = TfidfVectorizer(analyzer=_identity, sublinear_tf=True)
        x = vectorizer.fit_transform(tokens)
        z = vectorizer.transform(_features(test, model))
    estimator = (LinearSVC(C=1, dual="auto", max_iter=5000, random_state=SEED)
                 if model == "svm" else LogisticRegression(C=1, max_iter=1000, solver="liblinear",
                                                           random_state=SEED))
    estimator.fit(x, [_label(r) for r in train], sample_weight=_weights(train))
    return estimator.decision_function(z)


def folds(pre, post):
    """Stratify by training speakers only; new post speakers do not affect any fit."""
    labels = {r["speaker"]: r["camp"] for r in pre}
    counts = Counter(labels.values())
    k = min(5, *(counts[c] for c in CAMPS))
    if k < 2:
        return []

    def rank(speaker):
        return int(sha256(f"{SEED}:{speaker}".encode()).hexdigest(), 16)

    fold = {}
    for c in CAMPS:
        ids = sorted((sp for sp in labels if labels[sp] == c), key=rank)
        fold.update({sp: i % k for i, sp in enumerate(ids)})
    for r in post:
        sp = r["speaker"]
        if sp not in fold:
            fold[sp] = rank(sp) % k
    a = np.array([fold[r["speaker"]] for r in pre])
    b = np.array([fold[r["speaker"]] for r in post])
    return [(np.flatnonzero(a != i), np.flatnonzero(a == i), np.flatnonzero(b == i))
            for i in range(k)]


def _grouped(rows, scores, by_meeting=False):
    sums = defaultdict(list)
    for r, score in zip(rows, scores, strict=True):
        group = r["conf"] if by_meeting else None
        sums[group, r["speaker"], _label(r)].append(score)
    return {k: float(np.mean(v)) for k, v in sorted(sums.items())}


def _meeting_auc(rows, scores):
    groups = defaultdict(list)
    for (conf, _, label), score in _grouped(rows, scores, True).items():
        groups[conf].append((label, score))
    within = []
    for pairs in groups.values():
        labels, margins = zip(*pairs)
        if len(set(labels)) == 2:
            within.append(roc_auc_score(labels, margins))
    return {"meetings_both_camps": len(within),
            "within_meeting_auc": float(np.mean(within)) if within else None}


def _resample_auc(y, margins):
    """Stratified bootstrap of fixed speaker scores, keeping the two camps' sizes.

    Use Mann-Whitney pair weights to avoid refitting or materializing all draws.
    Rows of different model runs share the same draws when speakers coincide.
    """
    pos, neg = margins[y == 1], margins[y == 0]
    rng = np.random.default_rng(SEED)
    wins = (pos[:, None] > neg).astype(float) + 0.5 * (pos[:, None] == neg)
    a = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=BOOTSTRAPS)
    b = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)), size=BOOTSTRAPS)
    return ((a @ wins) * b).sum(axis=1) / wins.size


def metrics(rows, scores):
    """One vote per speaker. A missing camp never gets a spurious AUC of 0.5."""
    means = _grouped(rows, scores)
    y = np.array([k[-1] for k in means], dtype=int)
    s = np.array(list(means.values()))
    result = {"speeches": len(rows), "speakers": len(means),
              "democratic": int((y == 0).sum()), "conservative": int((y == 1).sum()),
              "auc": None, "ci95": None, "accuracy": None, "balanced_accuracy": None,
              **_meeting_auc(rows, scores)}
    if len(set(y)) < 2:
        return result, None
    correct = ((s > 0) == y)
    result.update(auc=float(roc_auc_score(y, s)), accuracy=float(correct.mean()),
                  balanced_accuracy=float(np.mean([correct[y == i].mean() for i in (0, 1)])))
    draws = None
    if min(result[c] for c in CAMPS) >= 5:
        draws = _resample_auc(y, s)
        result["ci95"] = np.quantile(draws, [0.025, 0.975]).tolist()
    return result, draws


def _take(rows, indexes):
    return [rows[i] for i in indexes]


def _score_splits(pre, post, model, splits):
    pre_margin = np.empty(len(pre))
    post_margin = np.empty(len(post))
    for train, val, transfer in splits:
        preds = predict(_take(pre, train), _take(pre, val) + _take(post, transfer), model)
        pre_margin[val] = preds[:len(val)]
        post_margin[transfer] = preds[len(val):]
    known = {r["speaker"] for r in pre}
    repeat = [r for r in post if r["speaker"] in known]
    return {"pre_unseen": metrics(pre, pre_margin),
            "post_unseen": metrics(post, post_margin),
            "post_returning": metrics(repeat, predict(pre, repeat, model))}


def compare(pre, post, controls):
    """Run paired ablations, plus a separate same-meeting control on matched data."""
    labels = defaultdict(set)
    for r in pre + post:
        labels[r["speaker"]].add(r["camp"])
    changing = {s for s in labels if len(labels[s]) > 1}
    pre = [r for r in pre if r["speaker"] not in changing]
    post = [r for r in post if r["speaker"] not in changing]
    result = {"excluded_cross_camp_speakers": len(changing), "models": {}, "contrasts": {}}

    def evaluate(train, test, inputs, contrasts):
        splits = folds(train, test)
        if not splits:
            return
        scores = {name: _score_splits(a, b, m, splits) for name, (a, b, m) in inputs.items()}
        for name, parts in scores.items():
            result["models"][name] = {k: v[0] for k, v in parts.items()}
        for x, y in contrasts:
            diffs = {}
            for part, (left, a) in scores[x].items():
                right, b = scores[y][part]
                if left["auc"] is not None and right["auc"] is not None:
                    diffs[part] = {"auc_delta": left["auc"] - right["auc"],
                                   "ci95": None if a is None or b is None else
                                   np.quantile(a-b, [0.025, 0.975]).tolist()}
            result["contrasts"][x + "_minus_" + y] = diffs

    evaluate(pre, post, {m: (pre, post, m) for m in MODELS},
             [("logit", "without_cues"), ("logit", "cues")])
    matched_pre = [r for r in pre if key(r) in controls]
    matched_post = [r for r in post if key(r) in controls]
    result["matched_speeches"] = {"pre": len(matched_pre), "post": len(matched_post)}
    evaluate(matched_pre, matched_post, {
        "matched_target": (matched_pre, matched_post, "logit"),
        "matched_control": ([controls[key(r)] for r in matched_pre],
                            [controls[key(r)] for r in matched_post], "logit"),
    }, [("matched_target", "matched_control")])
    if not result["models"]:
        result["skipped"] = "Need at least two pre-turnover speakers per camp."
    return result
