"""Matched synthetic-injection ROC AUC and paired win estimates.

Each (seed, tier, p, target) contributes one positive and all three controls.
ROC AUC compares every positive to every control *within the same tier and p*.
Paired wins compare the two observations of the same item. Both count ties as
half a win. Higher scores indicate more separation.

The primary analysis averages the available near-donor p <= 0.20 estimates
with equal weight per p. All test seeds are pooled within p. One bootstrap
draw resamples target names, carrying along every seed, p, method and control.
This preserves dependencies when names recur. Intervals are conditional on
the selected donors, input corpus, and training runs.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np


_LEVELS = (0.05, 0.10, 0.20, 0.35, 0.50)
_CONDITIONS = ("positive", "C1", "C2", "C3")
_CONTROLS = _CONDITIONS[1:]
_CONTRASTS = (("tuned_prt", "tr"), ("tuned_prt", "base_prt"))
_FIELDS = {"seed", "tier", "p", "target", "donor", "condition", "scores"}
_SEED = 170510
_DRAWS = 1000


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(float(value))


def _split_rows(rows):
    """Require the same model set in every condition of a given analysis."""
    groups = {False: {}, True: {}}
    names = {}
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping) or not _FIELDS.issubset(r):
            raise ValueError(f"Row {i} is missing required fields")
        seed, tier, p = r["seed"], r["tier"], r["p"]
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError(f"Invalid seed at row {i}")
        if tier not in ("near", "random") or not _number(p):
            raise ValueError(f"Invalid tier or p at row {i}")
        level = next((v for v in _LEVELS if abs(v - float(p)) < 1e-7), None)
        if level is None:
            raise ValueError(f"Unsupported injection fraction at row {i}")
        target, donor, cond = r["target"], r["donor"], r["condition"]
        if (cond not in _CONDITIONS or not isinstance(target, str) or not target.strip()
                or not isinstance(donor, str) or (cond == "positive" and not donor.strip())
                or target == donor):
            raise ValueError(f"Invalid target, donor or condition at row {i}")
        scores = r["scores"]
        if (not isinstance(scores, Mapping) or not scores
                or any(not isinstance(k, str) or not k.strip() or not _number(v)
                       for k, v in scores.items())):
            raise ValueError(f"Invalid model scores at row {i}")
        development = seed == 0
        models = names.setdefault(development, tuple(sorted(scores)))
        if scores.keys() != set(models):
            raise ValueError(f"Model set differs at row {i}")
        key = (tier, level, int(seed), target)
        item = groups[development].setdefault(key, {})
        if cond in item:
            raise ValueError(f"Duplicate {cond} for {key}")
        item[cond] = (donor, [float(scores[m]) for m in models])

    if not names:
        raise ValueError("No injection rows")
    result = {}
    for dev, items in groups.items():
        cells = defaultdict(list)
        for key, item in sorted(items.items()):
            missing = set(_CONDITIONS) - item.keys()
            if missing:
                raise ValueError(f"Missing {sorted(missing)} for {key}")
            if len({v[0] for v in item.values() if v[0]}) > 1:
                raise ValueError(f"Inconsistent donor for {key}")
            tier, p, seed, target = key
            cells[tier, p].append((seed, target, [item[c][1] for c in _CONDITIONS]))
        result[dev] = (cells, names.get(dev, ()))
    return result[False], result[True]


def _weighted_metrics(positive, control, weights):
    """All replicates at once, without materializing an item-by-item win matrix."""
    n = weights.sum(axis=1)
    order = np.argsort(control)
    negatives = control[order]
    left = np.searchsorted(negatives, positive, side="left")
    right = np.searchsorted(negatives, positive, side="right")
    prefix = np.empty((len(n), len(order) + 1), dtype=np.float64)
    prefix[:, 0] = 0
    np.cumsum(weights[:, order], axis=1, out=prefix[:, 1:])
    # lower rank + upper rank = twice the wins plus all tied mass.
    auc = ((prefix[:, left] + prefix[:, right]) * weights).sum(axis=1) / (2 * n**2)
    wins = (positive > control).astype(float) + 0.5 * (positive == control)
    paired = (weights * wins).sum(axis=1) / n
    return np.column_stack((auc, paired))


def _estimates(samples):
    estimates = {"auc": float(samples[0, 0]), "paired_win": float(samples[0, 1])}
    if len(samples) > 1:
        limits = np.quantile(samples[1:], [0.025, 0.975], axis=0)
        estimates.update(auc_ci95=limits[:, 0].tolist(), paired_win_ci95=limits[:, 1].tolist())
    return estimates


def _counts(cells):
    items = [(s, t) for cell in cells for s, t, _ in cell]
    return {"n_items": len(items), "n_targets": len({t for _, t in items}),
            "n_seed_targets": len(set(items)), "seeds": sorted({s for s, _ in items})}


def _summary(cells, models, draws=0):
    """The first row always contains unit weights for the original estimate."""
    result = _counts(cells)
    targets = sorted({t for cell in cells for _, t, _ in cell})
    ids = {t: i for i, t in enumerate(targets)}
    n = len(targets)
    indexes = [np.array([ids[t] for _, t, _ in cell]) for cell in cells]
    counts = np.ones((1, n), dtype=np.float64)
    if draws and n >= 2:
        rng = np.random.default_rng(_SEED)
        replicas = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        # If rates have different target pools, a draw can empty an entire
        # rate. Drop that draw for ALL models, controls, metrics and contrasts.
        valid = np.ones(draws, dtype=bool)
        for ix in indexes:
            valid &= replicas[:, np.unique(ix)].sum(axis=1) > 0
        counts = np.vstack((counts, replicas[valid]))
    result["controls"] = {c: {} for c in _CONTROLS}
    if draws:
        result["valid_draws"] = len(counts) - 1
        result["contrasts"] = {c: {} for c in _CONTROLS}
        result["unavailable_contrasts"] = [a + "_minus_" + b for a, b in _CONTRASTS
                                           if a not in models or b not in models]

    def report(values):
        estimates = _estimates(values)
        if draws and len(values) == 1:
            estimates.update(auc_ci95=None, paired_win_ci95=None)
        return estimates

    arrays = [np.asarray([r[2] for r in cell], dtype=float) for cell in cells]
    weights = [counts[:, ix] for ix in indexes]
    for k, control in enumerate(_CONTROLS, 1):
        estimates = {}
        for j, model in enumerate(models):
            values = [_weighted_metrics(a[:, 0, j], a[:, k, j], w)
                      for a, w in zip(arrays, weights)]
            estimates[model] = np.mean(values, axis=0)
            result["controls"][control][model] = report(estimates[model])
        if draws:
            for a, b in _CONTRASTS:
                if a in estimates and b in estimates:
                    result["contrasts"][control][a + "_minus_" + b] = report(
                        estimates[a] - estimates[b])
    return result


def _by_tier(cells, models):
    table = {}
    for (tier, level), cell in cells.items():
        table.setdefault(tier, {})[f"{level:.2f}"] = _summary([cell], models)
    return table


def summarize(rows):
    """Return JSON-safe estimates. Seed zero never contributes to test metrics.

    Rows may omit entire rate or tier cells. Missing controls for any observed
    item, duplicate observations and inconsistent score sets raise ValueError.
    An absent primary analysis is None. With only one independent target,
    primary confidence limits are None. Development includes point scores only.
    """
    (test, models), (dev, dev_models) = _split_rows(rows)
    rates = sorted(p for tier, p in test if tier == "near" and p <= 0.20)
    primary = None
    if rates:
        primary = _summary([test["near", p] for p in rates], models, _DRAWS)
        primary["p_values"] = rates
    totals = _counts(test.values())
    return {"test_seeds": totals.pop("seeds"), **totals, "models": list(models),
            "bootstrap": {"draws": _DRAWS, "seed": _SEED, "unit": "target",
                          "method": "paired percentile", "level": 0.95},
            "by_tier": _by_tier(test, models), "primary": primary,
            "development": {"by_tier": _by_tier(dev, dev_models), "models": list(dev_models)}
                           if dev else None}
