"""Synthetic examples only. No real texts, saved scores, or model files."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare import injection_stats as stats


def observations(seed, p, words, tier="near"):
    result = []
    for word, pos, ctrl in words:
        for cond in ("positive", "C1", "C2", "C3"):
            score = {"positive": pos, "C1": ctrl, "C2": pos, "C3": -ctrl}[cond]
            result.append({"target": word, "seed": seed, "tier": tier, "condition": cond,
                           "p": p, "donor": "선정" if cond == "positive" else "",
                           "scores": {"tr": float(-score), "tuned_prt": float(score),
                                      "base_prt": float(score)}})
    return result


def brute(pos, ctrl):
    def win(x, y):
        return 1.0 if x > y else 0.5 if x == y else 0.0
    return [np.mean([win(x, y) for x in pos for y in ctrl]),
            np.mean([win(x, y) for x, y in zip(pos, ctrl)])]


def test_weighted_ranks_match_explicit_duplication():
    x = np.asarray([2, -1, 2, 3, 4])
    y = np.asarray([1, -1, 3, 2, 2])
    weights = np.asarray([[1, 1, 1, 1, 1], [2, 0, 0, 0, 1], [3, 1, 0, 7, 4]])
    expected = [brute(np.repeat(x, w), np.repeat(y, w)) for w in weights]
    assert np.allclose(stats._weighted_metrics(x, y, weights), expected)


def test_separate_seed_zero_and_no_pooling_across_levels():
    rows = observations(0, .05, [("연습", -1, 9)])
    rows += observations(1, .05, [("책임", 2, 1), ("예산", 1, 0)])
    rows += observations(2, .05, [("책임", 3, 2)])
    rows += observations(1, .2, [("책임", 1000, 1010)])
    rows += observations(1, .35, [("공정", 1, 1)])
    rows += observations(1, .05, [("규제", 1, 1)], tier="random")
    result = stats.summarize(rows)
    assert result == stats.summarize(reversed(rows))
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["test_seeds"] == [1, 2]
    assert result["n_items"] == 6 and result["n_targets"] == 4
    assert result["development"]["by_tier"]["near"]["0.05"]["controls"]["C1"]["tr"]["auc"] == 1
    base = result["by_tier"]["near"]["0.05"]["controls"]["C1"]["tuned_prt"]
    assert base["auc"] == pytest.approx(brute([2, 1, 3], [1, 0, 2])[0])
    assert base["paired_win"] == 1
    primary = result["primary"]
    assert primary["p_values"] == [.05, .2]
    assert primary["n_targets"] == 2 and primary["n_items"] == 4
    assert primary["n_seed_targets"] == 3
    assert primary["controls"]["C1"]["tuned_prt"]["auc"] == pytest.approx(base["auc"] / 2)
    assert primary["controls"]["C1"]["tuned_prt"]["paired_win"] == .5
    assert 0 < primary["valid_draws"] < result["bootstrap"]["draws"]
    assert primary["controls"]["C2"]["tuned_prt"]["auc_ci95"] == [.5, .5]
    assert primary["controls"]["C2"]["tuned_prt"]["paired_win_ci95"] == [.5, .5]


def test_joint_draws_across_seeds_models_and_levels(monkeypatch):
    # Two seeds share target A. Every draw must include either both copies
    # of A for each sampled A or neither. C1 control ranks are all tied.
    monkeypatch.setattr(stats, "_DRAWS", 80)
    rows = observations(1, .05, [("A", 1, 0), ("B", -1, 0), ("C", 0, 0)])
    rows += observations(2, .05, [("A", 1, 0)])
    rows += observations(1, .10, [("A", -1, 0), ("B", 0, 0), ("C", 0, 0)])
    primary = stats.summarize(rows)["primary"]
    draws = np.random.default_rng(stats._SEED).multinomial(3, [1/3]*3, 80)
    samples = []
    for a, b, c in draws:
        p1 = (2*a + .5*c)/(2*a+b+c)
        p2 = .5*(b+c)/3
        samples.append((p1+p2)/2)
    lo, hi = np.quantile(samples, [.025, .975])
    model = primary["controls"]["C1"]["tuned_prt"]
    assert model["auc_ci95"] == pytest.approx([lo, hi])
    assert model["paired_win_ci95"] == pytest.approx([lo, hi])
    differences = primary["contrasts"]["C1"]
    assert differences["tuned_prt_minus_tr"]["auc_ci95"] == pytest.approx([2*lo-1, 2*hi-1])
    assert differences["tuned_prt_minus_base_prt"]["paired_win_ci95"] == [0, 0]


def test_limited_runs():
    rows = observations(1, .1, [("A", 1, -1)])
    for row in rows:
        del row["scores"]["base_prt"]
    primary = stats.summarize(rows)["primary"]
    assert primary["valid_draws"] == 0
    assert primary["controls"]["C1"]["tr"]["auc_ci95"] is None
    assert primary["unavailable_contrasts"] == ["tuned_prt_minus_base_prt"]
    assert stats.summarize(observations(2, .5, [("A", 1, 2)]))["primary"] is None
    dev = stats.summarize(observations(0, .1, [("A", 1, -1)]))
    assert dev["test_seeds"] == [] and dev["primary"] is None and dev["by_tier"] == {}


@pytest.mark.parametrize("problem", ["no_rows", "missing_key", "missing_control", "duplicate",
                                     "scores", "nan", "inf", "unknown_condition", "bad_donor",
                                     "bad_seed", "p", "tier", "target", "empty_scores"])
def test_input_validation(problem):
    rows = observations(1, .1, [("A", 1, 2), ("B", 2, 1)])
    if problem == "no_rows":
        rows = []
    elif problem == "missing_key":
        del rows[-1]["scores"]
    elif problem == "missing_control":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "scores":
        del rows[2]["scores"]["tr"]
    elif problem in ("nan", "inf"):
        rows[-1]["scores"]["tr"] = float(problem)
    elif problem == "unknown_condition":
        rows[-1]["condition"] = "C4"
    elif problem == "bad_donor":
        rows[1]["donor"] = "other"
    elif problem == "bad_seed":
        rows[0]["seed"] = False
    elif problem == "empty_scores":
        rows[0]["scores"] = {}
    else:
        rows[-1][problem] = {"p": 1.5, "tier": "far", "target": ""}[problem]
    with pytest.raises(ValueError):
        stats.summarize(rows)
