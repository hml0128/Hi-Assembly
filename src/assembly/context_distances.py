"""Descriptive differences in context for one term and one change of government.

The vocabulary and IDF use BOTH periods, including future speeches. These
vectors are for describing the observed corpus only. Do not pass them to
the classifier, select features with them or pool separate election windows.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .stance_features import split_cues

_CAMPS = ("conservative", "democratic")


def _cosine(left, right):
    if left is None or right is None:
        return None
    a, b = np.linalg.norm(left), np.linalg.norm(right)
    # Equal camp means can differ at floating-point precision after averaging.
    if min(a, b) <= 1e-12:
        return None
    return float(np.clip((left @ right) / (a * b), -1.0, 1.0))


def _condition(periods, remove_cues):
    docs = []
    cells = {(period, camp): [] for period in periods for camp in _CAMPS}
    dropped = Counter()
    for period, rows in periods.items():
        for row in rows:
            key = (period, row["camp"])
            if key not in cells:
                raise ValueError(f"Unexpected camp: {row['camp']!r}")
            tokens = row["tokens"]
            if isinstance(tokens, str):
                raise ValueError("Expected tokens as a list, not raw text")
            if remove_cues:
                tokens = split_cues(tokens)[1]
            if not tokens:
                dropped[key] += 1
                continue
            cells[key].append((len(docs), row["speaker"]))
            docs.append(tokens)

    # Keep one-syllable words and POS markers (안/MAG) intact. No frequency
    # cutoff, so each non-empty document becomes a nonzero unit vector.
    if docs:
        vectorizer = TfidfVectorizer(analyzer=lambda tokens: tokens, norm="l2", smooth_idf=True)
        matrix = vectorizer.fit_transform(docs)

    result, differences = {}, []
    for period in periods:
        summary, means = {}, {}
        for camp in _CAMPS:
            cell = cells[period, camp]
            counts = Counter(speaker for _, speaker in cell)
            summary[camp] = {
                "speeches": len(cell),
                "speakers": len(counts),
                "dropped_empty": dropped[period, camp],
            }
            if not cell:
                continue
            # Uniform over speakers, then over that speaker's speeches in
            # this cell. Only the final vocabulary-length mean is dense.
            weights = np.array([1 / (len(counts) * counts[s]) for _, s in cell])
            indices = [i for i, _ in cell]
            means[camp] = matrix[indices].T @ weights

        summary.update(prt=None, apd=None)
        delta = None
        if len(means) == 2:
            left, right = (means[c] for c in _CAMPS)
            similarity = _cosine(left, right)
            if similarity is not None:
                summary["prt"] = 1.0 - similarity
            # APD = sum_ij w_i v_j (1 - x_i · y_j) = 1 - μ_C · μ_D.
            # Renormalizing the means here would turn APD into PRT.
            summary["apd"] = float(np.clip(1.0 - left @ right, 0.0, 1.0))
            delta = left - right
        result[period] = summary
        differences.append(delta)
    result["signed_cosine"] = _cosine(*differences)
    return result


def context_distances(pre_rows: list[dict], post_rows: list[dict]) -> dict:
    """Return JSON-ready distances for full contexts and contexts without cues.

    Supply one row per speech with speaker, camp and pre-tokenized tokens.
    Each condition drops empty contexts before fitting pooled TF-IDF (raw
    counts, smoothed IDF, speech L2 normalization). Within each period and
    camp, average speeches per speaker, then speakers with equal weights.
    Do not L2-normalize individual speakers or the resulting camp means.

    PRT is the cosine distance between camp means. APD is the weighted
    mean cross-camp speech-pair distance. Both are null for a missing camp.
    Signed cosine compares conservative minus democratic mean vectors
    before and after the change and is null for absent or zero contrasts.
    """
    periods = {"pre": pre_rows, "post": post_rows}
    return {
        "all": _condition(periods, remove_cues=False),
        "without_cues": _condition(periods, remove_cues=True),
    }
