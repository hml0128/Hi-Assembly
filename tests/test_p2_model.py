"""P2 comparator tests on artificial occurrences only."""
import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.p3_compare import p2_model as p2


def examples(period="pre", flip=False, n=10):
    return [
        {"period": period, "speaker": f"synthetic-{i}-{j}", "camp": camp,
         "stratum": "공통", "tokens": [["가", "나"][i ^ flip], "단어"]}
        for i, camp in enumerate(("con", "dem")) for j in range(n)
    ]


@pytest.mark.parametrize("flip,accuracy", [(True, 0.0), (False, 1.0)])
def test_full_transfer_uses_pre_labels_only(flip, accuracy):
    rows = examples() + examples("post", flip)
    before = deepcopy(rows)
    result = p2.fit_word(rows)
    assert rows == before
    assert result["folds"] == 5 and result["passed"] and result["reason"] is None
    assert result["pre_accuracy"] == result["pre_auc"] == result["pre_balanced_accuracy"] == 1
    assert result["post_accuracy"] == result["post_balanced_accuracy"] == accuracy
    assert result["post_unseen_accuracy"] == result["post_auc"] == accuracy
    assert result["reversed"] is flip
    assert result["post_committee_accuracy"] == result["post_majority_accuracy"] == .5
    assert p2.fit_word(rows) == result
    assert "synthetic-" not in json.dumps(result, allow_nan=False)


def test_only_mapped_features_and_in_fold_vocab():
    train = examples()
    train[0]["tokens"] = ["가", "가", "공통"]
    train[0]["other"] = "metadata"
    vec, _ = p2._fit(train, p2._labels(train), p2._features)
    assert set(vec.vocabulary_) == {"w:가", "w:나", "w:공통", "w:단어", "c:공통"}
    x = vec.transform([train[0]])
    assert x[0, vec.vocabulary_["w:가"]] == 2
    assert x[0, vec.vocabulary_["c:공통"]] == 1
    unknown = dict(train[0], tokens=["처음본말"], stratum="새위원회")
    assert vec.transform([unknown]).nnz == 0
    assert "w:처음본말" not in vec.vocabulary_


def test_held_out_speakers_never_seen_in_cv_or_unseen_transfer(monkeypatch):
    pre = examples()
    # A speaker with both labels must still be kept together.
    pre += [dict(pre[0], camp="dem", tokens=["나"]), *pre[:5]]
    post = examples("post", n=12)
    fitted_by = {}
    old_fit, old_margins = p2._fit, p2._margins
    unseen = []

    def fit(train, y, analyzer):
        assert all(r["period"] == "pre" for r in train)
        model = old_fit(train, y, analyzer)
        fitted_by[id(model[1])] = {r["speaker"] for r in train}
        return model

    def margins(model, test):
        speakers = fitted_by[id(model[1])]
        if len(speakers) < len({r["speaker"] for r in pre}):
            assert speakers.isdisjoint(r["speaker"] for r in test)
            unseen.extend(r["speaker"] for r in test if r["period"] == "post")
        return old_margins(model, test)

    monkeypatch.setattr(p2, "_fit", fit)
    monkeypatch.setattr(p2, "_margins", margins)
    result = p2.fit_word(pre + post)
    assert result["passed"]
    assert sorted(unseen) == sorted(r["speaker"] for r in post)


def test_weak_pre_model_never_reads_post_tokens_or_labels():
    # All speakers have the same number of examples of each class.
    pre = examples()
    for row in pre:
        row["speaker"] = row["speaker"].split("-")[-1]
        row["tokens"] = []
    result = p2.fit_word(pre + [{"period":"post"}])
    assert result["pre_accuracy"] == result["pre_majority_accuracy"] == .5
    assert result["pre_auc"] == result["pre_committee_accuracy"] == .5
    assert not result["passed"] and result["reason"] == "below_pre_threshold"
    assert result["reversed"] is None
    assert all(v is None for k,v in result.items() if k.startswith("post_"))


def test_gate_inclusive_at_55_and_reversal_strict_below_half(monkeypatch):
    def fake_predict(train, y, test):
        return None, np.array([r["score"] for r in test]), False, False

    monkeypatch.setattr(p2, "_predict", fake_predict)
    monkeypatch.setattr(p2, "_unseen_accuracy", lambda *args: .5)
    pre, post = examples(), examples("post")
    for i,r in enumerate(pre):
        r["score"] = 1 if i < 19 else -1
    for r in post:
        r["score"] = 1
    result = p2.fit_word(pre + post)
    assert result["pre_accuracy"] == .55 and result["passed"]
    assert result["post_accuracy"] == .5 and result["reversed"] is False


def test_pooled_weighted_by_occurrence_not_speaker():
    pre = examples()
    post = examples("post") + [dict(examples("post")[0], tokens=["나"])] * 80
    result = p2.fit_word(pre + post)
    assert result["post_accuracy"] == .2
    assert result["post_balanced_accuracy"] == pytest.approx((10/90 + 1)/2)
    # Train is tied, so the majority prediction remains dem despite post imbalance.
    assert result["post_majority_accuracy"] == .1


def test_empty_text_still_allows_committee_signal():
    rows = examples() + examples("post")
    for row in rows:
        row.update(tokens=[], stratum="교육" if row["camp"]=="con" else "문화")
    result = p2.fit_word(rows)
    assert result["pre_accuracy"] == result["pre_committee_accuracy"] == 1
    assert result["post_accuracy"] == result["post_committee_accuracy"] == 1


@pytest.mark.parametrize("pre", [[], examples(n=4), examples()[:10]])
def test_fewer_than_five_groups_in_either_camp(pre):
    result = p2.fit_word(pre + examples("post"))
    assert not result["passed"] and result["reason"] == "insufficient_pre_groups"
    assert result["folds"] == 0 and result["pre_accuracy"] is None
    assert result["reversed"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("post", [[], examples("post")[:3]])
def test_pre_gate_survives_missing_post_classes(post):
    result = p2.fit_word(examples() + post)
    assert result["passed"] and result["reason"] == "insufficient_post_classes"
    assert result["post_accuracy"] is None and result["reversed"] is None


@pytest.mark.parametrize("field,value", [
    ("period", "future"), ("camp", "third"), ("speaker", None),
    ("stratum", ""), ("tokens", "raw"), ("tokens", [42]),
])
def test_invalid_inputs_fail_explicitly(field,value):
    rows = examples()
    rows[0][field] = value
    with pytest.raises(ValueError):
        p2.fit_word(rows)
