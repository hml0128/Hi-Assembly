"""Synthetic checks for the blinded 2017 review pipeline."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare.analyze_review import COLUMNS, join, summarize, correlation, token_check


def test_token_check_is_local_only():
    contexts = [dict(conf="1", seq=i, term="책임", date="2017-07-10", index=0,
                     camp="democratic", tokens=t)
                for i, t in enumerate([["병원", "장"], ["병원장"]])]
    keys = [dict(pair_id="P00014", conf_A="1", conf_B="1", seq_A="0", seq_B="1")]
    rows = [dict(pair_id="P00014", text_A="병원장은", text_B="병원장님", tfidf_cosine=0)]
    assert token_check(contexts, keys, rows)["after"] == 1
    assert contexts[0]["tokens"] == ["병원", "장"] and rows[0]["tfidf_cosine"] == 0
    rows[0]["text_A"] = "다른 예"
    with pytest.raises(ValueError):
        token_check(contexts, keys, rows)


def fixture(n=5):
    pairs, keys, a, b, models = [], [], [], [], {}
    for i in range(n):
        pid = f"P{i:05}"
        pairs.append(dict(pair_id=pid, text_A="가 【책임】", text_B="나 【책임】"))
        keys.append(dict(pair_id=pid, relation="between", period="pre",
                         conf_A="1", conf_B="1", speaker_A="a", speaker_B="b",
                         camp_A="democratic", camp_B="conservative",
                         date_A="2017-05-09", date_B="2017-05-09"))
        a.append(dict(pair_id=pid, meaning_0_4=str(i), same_topic="동일 안건",
                      stance_A="불명", stance_B="중립", criterion_A="가", criterion_B="나"))
        b.append(dict(a[-1], meaning_0_4=str(max(i, 1))))
        models[pid] = dict.fromkeys(COLUMNS, i/5)
    return pairs, keys, [a, b[::-1]], models


def test_mean_and_available_pairs():
    rows = join(*fixture())
    assert rows[0]["mean_score"] is None
    out = summarize(rows)
    assert out["total"] == 5 and out["usable"] == out["exact"] == out["within_one"] == 4
    assert out["quadratic_kappa"] == 1
    assert out["cells"]["pre"]["between"] == {"mean": 2.5, "usable": 4, "n": 5}
    assert out["cells"]["post"]["within"]["mean"] is None
    assert out["same_agenda_groups"] == {"between": 4}
    assert out["stance_agreement"] == 10
    assert out["correlations"]["margin_gap"]["spearman"] == 1


def test_empty_similarity_and_ties():
    rows = join(*fixture())
    rows[2]["tfidf_cosine"] = None
    assert correlation(rows, "tfidf_cosine")["n"] == 3
    for row in rows:
        row["tfidf_cosine"] = 0
    assert correlation(rows, "tfidf_cosine") == {
        "n": 4, "zero_scores": 4, "spearman": None, "leave_one_out": None}
    assert summarize(rows[:1])["quadratic_kappa"] is None


@pytest.mark.parametrize("problem", ["mismatch", "reused", "invalid", "wrong_group", "date", "term"])
def test_refuse_bad_inputs(problem):
    pairs, keys, reviewers, models = fixture()
    if problem == "mismatch":
        reviewers[0].pop()
    elif problem == "reused":
        reviewers[1].append(reviewers[1][0])
    elif problem == "invalid":
        reviewers[0][0]["meaning_0_4"] = "5"
    elif problem == "wrong_group":
        keys[0]["relation"] = "within"
    elif problem == "date":
        keys[0]["date_A"] = "2017-05-10"
    else:
        pairs[0]["text_B"] = "다른 표적어"
    with pytest.raises(ValueError):
        join(pairs, keys, reviewers, models)
