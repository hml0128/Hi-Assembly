"""Synthetic contexts and key rows only. No review or corpus files required."""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare import score_review_pairs as review  # noqa: E402
from assembly.compare_contexts import folds, predict  # noqa: E402

C, D = "conservative", "democratic"
PRE, POST = "2017-05-09", "2017-05-10"


def speech(speaker, camp, seq, *tokens, day=PRE):
    return dict(speaker=speaker, camp=camp, seq=seq, conf="17", term="책임",
                date=day, index=2, tokens=list(tokens))


def pair(a, b, pair_id="P00001"):
    fields = ("date", "speaker", "camp", "conf", "seq", "index")
    return {"pair_id": pair_id, **{
        f"{field}_{side}": str(row[field])
        for side, row in (("A", a), ("B", b)) for field in fields
    }}


def sample():
    pre = [
        speech("a", C, 1, "학교", "반대"), speech("b", C, 2, "학교", "교원"),
        speech("c", D, 3, "주택", "찬성"), speech("d", D, 4, "주택", "세금"),
    ]
    post = [
        speech("a", C, 5, "주택", day=POST),
        speech("e", D, 6, "학교", day=POST),
    ]
    return pre, post


def test_raw_signed_margins_equal_held_out_fold_predictions():
    pre, post = sample()
    keys = [pair(pre[0], pre[2]), pair(*post, pair_id="P00002")]
    result = review.score_pairs(pre + post, keys)
    expected = {}
    for train, val, transfer in folds(pre, post):
        test = [pre[i] for i in val] + [post[i] for i in transfer]
        fit = [pre[i] for i in train]
        assert not {r["speaker"] for r in fit} & {r["speaker"] for r in test}
        expected.update(zip((r["seq"] for r in test), predict(fit, test, "logit"), strict=True))
    for pid, i, j in (("P00001", 1, 3), ("P00002", 5, 6)):
        row = result[pid]
        assert row["prediction_A"] == pytest.approx(expected[i])
        assert row["prediction_B"] == pytest.approx(expected[j])
        assert row["margin_gap"] == pytest.approx(abs(expected[i] - expected[j]))
        assert row["tfidf_cosine"] == row["without_cues_cosine"] == 0.0
        assert all(type(value) is float for value in row.values())
    assert result["P00002"]["prediction_A"] < 0 < result["P00002"]["prediction_B"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_pooled_raw_counts_first_window_and_cue_specific_empty_filter():
    rows = [
        speech("a", C, 1, "법", "쌀", "쌀"), speech("b", C, 2, "법"),
        speech("c", D, 3, "찬성"), speech("d", D, 4),
        speech("a", C, 5, "법", day=POST), speech("e", D, 6, "법", day=POST),
    ]
    extras = [
        {**rows[0], "index": 5, "tokens": ["쌀"]},
        {**rows[0], "term": "공정", "tokens": ["쌀"]},
        speech("a", D, 7, "쌀", day="2016-05-09"),
        speech("b", D, 8, "쌀", day="2018-05-10"),
        speech("x", "other", 9, "쌀"),
    ]
    keys = [pair(rows[0], rows[1]), pair(rows[0], rows[2], "cue"), pair(rows[0], rows[3], "empty")]
    result = review.score_pairs(extras + rows, keys)
    assert result == review.score_pairs(rows, keys)
    # Five non-empty full documents, but four after removing the cue-only one.
    for name, n in (("tfidf_cosine", 5), ("without_cues_cosine", 4)):
        law = 1 + math.log((n + 1) / 5)
        rice = 1 + math.log((n + 1) / 2)
        assert result["P00001"][name] == pytest.approx(law / math.hypot(law, 2 * rice))
        assert result["empty"][name] is None
    assert result["cue"]["tfidf_cosine"] == 0
    assert result["cue"]["without_cues_cosine"] is None


def test_empty_vocabulary_follows_classifier_fallback():
    pre, _ = sample()
    result = review.score_pairs([{**r, "tokens": []} for r in pre], [pair(*pre[:2])])
    assert result["P00001"] == {
        "tfidf_cosine": None, "without_cues_cosine": None, "margin_gap": 0.0,
        "prediction_A": 0.0, "prediction_B": 0.0,
    }
    assert review.score_pairs([], []) == {}


@pytest.mark.parametrize("field", ["speaker_A", "conf_B", "seq_A", "index_B", "date_A", "camp_B"])
def test_every_identity_field_must_match_the_first_occurrence(field):
    pre, _ = sample()
    item = pair(*pre[:2])
    item[field] = "5" if field == "index_B" else "mismatch"
    with pytest.raises(ValueError, match="no matching first context"):
        review.score_pairs(pre + [{**pre[1], "index": 5}], [item])


def test_reject_duplicate_ids_and_insufficient_folds():
    pre, _ = sample()
    item = pair(*pre[:2])
    with pytest.raises(ValueError, match="duplicate pair_id"):
        review.score_pairs(pre, [item, item])
    with pytest.raises(ValueError, match="two pre-turnover"):
        review.score_pairs(pre[:3], [item])


def test_speaker_switches_omit_from_logit_but_not_descriptive_cosines():
    pre, post = sample()
    first = speech("switch", C, 7, "학교")
    last = speech("switch", D, 8, "학교", day=POST)
    rows = pre + post + [first, last]
    item = pair(*pre[:2])
    original = review.score_pairs(pre + post, [item])["P00001"]
    changed = review.score_pairs(rows, [item])["P00001"]
    assert changed["tfidf_cosine"] != pytest.approx(original["tfidf_cosine"])
    for name in ("prediction_A", "prediction_B", "margin_gap"):
        assert changed[name] == original[name]
    with pytest.raises(ValueError, match="cross-camp"):
        review.score_pairs(rows, [pair(first, pre[1])])
