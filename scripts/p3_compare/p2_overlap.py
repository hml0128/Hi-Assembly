"""Exploratory F1-only check of speaker overlap, separate from the frozen comparator."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare import p2_model as model
from scripts.p3_compare.p2_run import (
    SPEC, by_word, check_final, environment, materialize, protocol, read, workdir,
)


def summarize(y, scores, fold):
    """Pair predictions on returning speakers only. No majority voting across models."""
    y, scores, fold = map(np.asarray, (y, scores, fold))
    if y.ndim != 1 or scores.shape != (model.FOLDS, y.size) or fold.shape != y.shape:
        raise ValueError("Unexpected prediction shape")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid labels or scores")
    if not np.isin(fold, np.arange(-1, model.FOLDS)).all():
        raise ValueError("Invalid held-out fold")
    idx = np.flatnonzero(fold >= 0)
    summary = dict(n_returning=int(idx.size), n_new=int(y.size-idx.size),
                   known_accuracy=None, excluded_accuracy=None, gap=None)
    if idx.size:
        correct = (scores[:, idx] > 0) == y[idx]
        excluded = correct[fold[idx].astype(int), np.arange(idx.size)]
        included = (correct.sum(axis=0) - excluded) / (model.FOLDS - 1)
        summary.update(known_accuracy=float(included.mean()), excluded_accuracy=float(excluded.mean()),
                       gap=float(np.mean(included - excluded)))
    return summary


def evaluate(rows, expected):
    """Use the same five fits on every post-turnover occurrence of a given word."""
    eligible = [r for r in rows if r["camp"] in ("con", "dem")]
    pre, post = ([r for r in eligible if r["period"] == p] for p in ("pre", "post"))
    if (len(pre), len(post)) != (expected["n_pre"], expected["n_post"]):
        raise ValueError("Changed data")
    y, z = model._labels(pre), model._labels(post)
    splits = model._splits(pre, y)
    held = {}
    pre_scores = np.full(len(pre), np.nan)
    scores = np.full((model.FOLDS, len(post)), np.nan)
    with threadpool_limits(limits=1):
        for k, (train, valid) in enumerate(splits):
            fit = model._fit([pre[i] for i in train], y[train], model._features)
            pre_scores[valid] = model._margins(fit, [pre[i] for i in valid])
            scores[k] = model._margins(fit, post)
            held.update((pre[i]["speaker"], k) for i in valid)
    folds = np.array([held.get(r["speaker"], -1) for r in post])
    # Check both published cross-fitted predictions before computing a new contrast.
    validation = [held.get(r["speaker"], model._rank(r["speaker"]) % model.FOLDS) for r in post]
    unseen = scores[validation, np.arange(len(post))]
    if (not np.isfinite(pre_scores).all() or
            np.mean((pre_scores > 0) == y) != expected["pre_accuracy"] or
            np.mean((unseen > 0) == z) != expected["post_unseen_accuracy"]):
        raise ValueError("Original cross-validation or transfer accuracy did not reproduce")
    return dict(term=expected["term"], group=expected["group"],
                returning_speakers=len({r["speaker"] for r in post if r["speaker"] in held}),
                min_training_n=min(len(t) for t, _ in splits), max_training_n=max(len(t) for t, _ in splits),
                **summarize(z, scores, folds))


def main():
    out = ROOT / "results/p2_f1"
    report = read(out / "summary.json")
    check_final(report, protocol(), environment())
    work = workdir("F1")
    source = read(work / "source.json")
    if source["manifest"] != report["meeting_manifest"]:
        raise ValueError("Different meeting manifest")
    paths = materialize("F1", source)
    eligible = {r["term"]: r for r in report["rows"]
                if r["variant"] == "main" and r["post_accuracy"] is not None}
    rows = [evaluate(data, eligible[w["term"]])
            for w, data in by_word(paths, read(SPEC)["words"], work) if w["term"] in eligible]
    if not rows or len(rows) != len(eligible):
        raise ValueError("Missing word results")
    dest = out / "speaker_overlap.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)
    print("Verified original predictions and saved paired comparisons for", len(rows), "words")


if __name__ == "__main__":
    main()
