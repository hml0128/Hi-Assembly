"""Speaker-label randomization check for the full-context logistic model.

Keep the split, each speaker's utterances, and whether they return together.
The test checks for predictive structure, not the presence of semantic change.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .compare_contexts import CAMPS, SEED, _identity, folds


def _auc(y, scores):
    m = int(y.sum())
    if m == 0 or m == len(y):
        return None
    return float((rankdata(scores)[y == 1].sum() - m*(m+1)/2) / (m*(len(y)-m)))


def _cache(pre, post, speakers):
    ids = {sp: i for i, sp in enumerate(speakers)}
    x = np.array([ids[r["speaker"]] for r in pre + post], dtype=int)
    membership = np.full(len(ids), -1)
    cached = []
    for train, val, transfer in folds(pre, post):
        test = np.concatenate([val, len(pre) + transfer])
        membership[x[test]] = len(cached)
        docs = [pre[i]["tokens"] for i in train]
        mat = None
        if any(docs):
            vec = TfidfVectorizer(analyzer=_identity, sublinear_tf=True)
            mat = vec.fit_transform(docs), vec.transform(
                [(pre[i] if i < len(pre) else post[i-len(pre)])["tokens"] for i in test])
        cached.append((x[train], test, mat))
    return x, membership, cached


def _trial(y, x, cached, cut):
    scores = np.zeros(len(x))
    for ids, test, mat in cached:
        if mat is None:
            continue
        counts = np.bincount(ids, minlength=len(y))
        sizes = np.bincount(y[counts > 0], minlength=2)
        weights = len(ids) / (2 * sizes[y[ids]] * counts[ids])
        fit = LogisticRegression(C=1, max_iter=1000, solver="liblinear", random_state=SEED)
        fit.fit(mat[0], y[ids], sample_weight=weights)
        scores[test] = fit.decision_function(mat[1])
    aucs = []
    for part in (slice(None, cut), slice(cut, None)):
        n = np.bincount(x[part], minlength=len(y))
        total = np.bincount(x[part], weights=scores[part], minlength=len(y))
        aucs.append(_auc(y[n > 0], total[n > 0]/n[n > 0]))
    return aucs


def randomization_check(pre, post, n=999):
    if n < 1:
        raise ValueError("Need at least one permutation")
    camps = defaultdict(set)
    for r in pre + post:
        camps[r["speaker"]].add(r["camp"])
    speakers = sorted(s for s, labels in camps.items() if len(labels) == 1)
    pre = [r for r in pre if len(camps[r["speaker"]]) == 1]
    post = [r for r in post if len(camps[r["speaker"]]) == 1]
    x, fold, cached = _cache(pre, post, speakers)
    if not cached:
        return {}
    labels = np.array([CAMPS.index(next(iter(camps[s]))) for s in speakers])
    visited = [set(x[:len(pre)]), set(x[len(pre):])]
    blocks = defaultdict(list)
    for i, f in enumerate(fold):
        blocks[f, i in visited[0], i in visited[1]].append(i)
    movable = [b for b in blocks.values() if len(set(labels[b])) == 2]
    observed = _trial(labels, x, cached, len(pre))
    rng = np.random.default_rng(SEED)
    trials = []
    for _ in range(n):
        y = labels.copy()
        for block in movable:
            y[block] = rng.permutation(labels[block])
        trials.append(_trial(y, x, cached, len(pre)))
    results = {"movable_speakers": sum(map(len, movable)), "permutations": n}
    for i, part in enumerate(("pre_unseen", "post_unseen")):
        if observed[i] is None or not movable:
            continue
        draws = np.array([a[i] for a in trials])
        exceed = ((draws >= observed[i]-1e-12) if not i else
                  (abs(draws-.5) >= abs(observed[i]-.5)-1e-12))
        results[part] = {"auc": observed[i], "null95": np.quantile(draws, [.025, .975]).tolist(),
                         "p": float((1 + exceed.sum())/(n+1))}
    return results
