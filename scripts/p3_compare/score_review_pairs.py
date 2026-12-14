"""Attach 2017 책임 model scores after blind review, using in-memory records only.

Cosines describe the pooled corpus. The logit margins are separate out-of-fold
predictions from pre-turnover training, positive for the conservative camp.
Never send the key or the predictions to blind raters.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from assembly.compare_contexts import CAMPS, folds, key, one_per_speech, period, predict  # noqa: E402
from assembly.stance_features import split_cues  # noqa: E402

_FIELDS = ("conf", "seq", "index", "date", "speaker", "camp")


def _pair_ids(rows, keys):
    # DictReader returns strings even for numeric occurrence indices.
    lookup = {tuple(str(row[field]) for field in _FIELDS): key(row) for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Ambiguous context identifiers")
    pairs = {}
    for item in keys:
        pid = item["pair_id"]
        if not pid or pid in pairs:
            raise ValueError("Missing or duplicate pair_id")
        sides = []
        for side in "AB":
            identity = tuple(str(item.get(f"{field}_{side}", "")) for field in _FIELDS)
            if identity not in lookup:
                raise ValueError(f"{pid} side {side}: no matching first context")
            sides.append(lookup[identity])
        pairs[pid] = sides
    return pairs


def _margins(pre, post):
    # Match compare_contexts.compare and _score_splits. A returning speaker
    # stays out of training for BOTH periods of that speaker's fold.
    labels = defaultdict(set)
    for row in pre + post:
        labels[row["speaker"]].add(row["camp"])
    pre = [r for r in pre if len(labels[r["speaker"]]) == 1]
    post = [r for r in post if len(labels[r["speaker"]]) == 1]
    splits = folds(pre, post)
    if not splits:
        raise ValueError("Need at least two pre-turnover speakers per camp")
    margins = {}
    for train, val, transfer in splits:
        fit = [pre[i] for i in train]
        test = [pre[i] for i in val] + [post[i] for i in transfer]
        for row, score in zip(test, predict(fit, test, "logit"), strict=True):
            margins[key(row)] = float(score)
    return margins


def _cosines(rows, pairs, remove_cues):
    # Match context_distances: pool all four cells, including speeches not
    # in the sample. Drop empty contexts BEFORE fitting the smoothed IDF.
    docs, offsets = [], {}
    for row in rows:
        tokens = row["tokens"]
        if remove_cues:
            tokens = split_cues(tokens)[1]
        if tokens:
            offsets[key(row)] = len(docs)
            docs.append(tokens)
    scores = dict.fromkeys(pairs)
    if not docs:
        return scores
    vectorizer = TfidfVectorizer(analyzer=lambda tokens: tokens, norm="l2", smooth_idf=True)
    matrix = vectorizer.fit_transform(docs)
    for pid, (a, b) in pairs.items():
        if a in offsets and b in offsets:
            # Unit vectors: sparse dot product, no all-pairs matrix.
            i, j = offsets[a], offsets[b]
            dot = matrix[i:i + 1].multiply(matrix[j:j + 1]).sum()
            scores[pid] = min(1.0, float(dot))
    return scores


def score_pairs(contexts, keys):
    """Return cosine similarities and held-out decision margins by pair ID.

    contexts contains screened occurrences. keys contains the two private
    identities per pair. Only the recorded term and first token index select
    occurrences. Empty vectors have undefined cosine (None). A key mismatch
    or a speaker excluded by the logit design is an error, never a zero score.
    """
    if not keys:
        return {}
    first = one_per_speech(
        r for r in contexts
        if r["term"] == "책임" and r["camp"] in CAMPS and period(r["date"], 2017)
    )
    pre = [r for r in first if period(r["date"], 2017) == "pre"]
    post = [r for r in first if period(r["date"], 2017) == "post"]
    rows = pre + post
    pairs = _pair_ids(rows, keys)
    margins = _margins(pre, post)
    full = _cosines(rows, pairs, remove_cues=False)
    stripped = _cosines(rows, pairs, remove_cues=True)
    result = {}
    for pid, (a, b) in pairs.items():
        if a not in margins or b not in margins:
            raise ValueError(f"{pid}: speaker excluded by the cross-camp rule")
        left, right = margins[a], margins[b]
        result[pid] = {
            "tfidf_cosine": full[pid],
            "without_cues_cosine": stripped[pid],
            "margin_gap": abs(left - right),
            "prediction_A": left,
            "prediction_B": right,
        }
    return result
