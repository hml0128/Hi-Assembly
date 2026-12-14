"""Regression tests for the speaker-level comparison, using no downloaded data."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from assembly import compare_contexts as cc
from scripts.p3_compare.pilot_data import select_meetings
from scripts.p3_compare.run_comparison import evaluate, save_jsonl, TERMS, WINDOW, CUE_TERMS


def examples(post=False, n=6):
    records = []
    for side, camp in enumerate(cc.CAMPS):
        for i in range(n):
            word = ["반대", "찬성"][side ^ post]
            records.append(dict(date="2017-07-10" if post else "2016-11-10", speaker=f"{camp}-{i}",
                                conf=str(int(post)), seq=len(records), term="공정", camp=camp,
                                tokens=[word, "공통"], index=1, total_tokens=4, mentions=1))
    return records


@pytest.mark.parametrize("day, expected", [
    ("2016-05-09", None), ("2016-05-10", "pre"), ("2017-05-09", "pre"),
    ("2017-05-10", "post"), ("2018-05-09", "post"), ("2018-05-10", None)
])
def test_half_open_window(day, expected):
    assert cc.period(day, 2017) == expected


def test_fixed_pilot_is_independent_of_csv_order_and_text():
    with (ROOT / "data/api/meetings.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    used = set()
    for year, n in ((2017, 119), (2022, 116)):
        chosen = select_meetings(rows, year)
        assert chosen == select_meetings(reversed(rows), year)
        assert all(cc.period(r["DATE"], year) for r in chosen)
        ids = {r["CONFER_NUM"] for r in chosen}
        assert len(ids) == n and not used.intersection(ids)
        used.update(ids)


def test_evaluation_has_no_training_speaker_even_with_repeated_speeches():
    pre, post = examples(), examples(True, n=9)
    pre += [dict(pre[0], seq=100)]
    splits = cc.folds(pre, post)
    assert len(splits) == 5
    for tr, val, transfer in splits:
        seen = {pre[i]["speaker"] for i in tr}
        assert all(pre[i]["speaker"] not in seen for i in val)
        assert all(post[i]["speaker"] not in seen for i in transfer)
    for field, count in [(1, len(pre)), (2, len(post))]:
        assert sorted(i for part in splits for i in part[field]) == list(range(count))


def test_reversal_and_empty_cues():
    pre, post = examples(), examples(True)
    controls = {cc.key(r): dict(r, tokens=["공통"]) for r in pre + post}
    result = cc.compare(pre, post, controls)
    json.dumps(result, allow_nan=False)
    for model in ("logit", "svm", "cues", "matched_target"):
        assert result["models"][model]["pre_unseen"]["auc"] == 1
        for part in ("post_unseen", "post_returning"):
            assert result["models"][model][part]["auc"] == 0
            assert result["models"][model][part]["within_meeting_auc"] == 0
    for model in ("frequency", "majority", "matched_control", "without_cues"):
        assert result["models"][model]["post_returning"]["auc"] == .5
    assert result["contrasts"]["logit_minus_without_cues"]["post_returning"]["ci95"] == [-.5, -.5]
    assert np.all(cc.predict([dict(r, tokens=["공통"]) for r in pre], post, "cues") == 0)


def test_repeated_and_missing():
    pre = examples()
    collapsed = cc.one_per_speech([dict(pre[0], index=10), *pre])
    assert collapsed[0]["mentions"] == 2 and collapsed[0]["index"] == 1
    assert len(collapsed) == len(pre)
    repeated = pre + [dict(pre[0], seq=20)]
    weights = cc._weights(repeated)
    assert weights[0] + weights[-1] == pytest.approx(weights[1])
    assert cc.metrics(pre[:2], [.1, .2])[0]["auc"] is None
    assert cc.metrics([], [])[0]["ci95"] is None
    assert not cc.compare(pre[:2], pre, {})["models"]
    assert cc.compare(pre, [dict(pre[0], camp=cc.CAMPS[1])], {})["excluded_cross_camp_speakers"] == 1


def test_unseen_tokens_never_fit_idf():
    pre = examples()
    tests = [dict(pre[0], tokens=["새단어"]*3), dict(pre[1], tokens=[])]
    assert cc.predict(pre, tests, "logit")[0] == cc.predict(pre, tests, "logit")[1]


def test_deterministic_score_interval_and_equal_meeting_weight():
    rows = examples()
    values = [0] * 6 + [1] * 6
    metrics, draws = cc.metrics(rows, values)
    assert metrics["ci95"] == [1, 1]
    np.testing.assert_equal(draws, cc.metrics(rows, values)[1])
    rows.extend([dict(rows[0], conf="b"), dict(rows[7], conf="b")])
    assert cc.metrics(rows, values + [1, 0])[0]["within_meeting_auc"] == .5


def test_cli_summary_and_skips(tmp_path):
    rows = examples() + examples(True)
    save_jsonl(tmp_path / "speeches.jsonl.gz",
               [dict(r, text="공정한 기준", pos="위원") for r in rows])
    save_jsonl(tmp_path / "contexts.jsonl.gz", rows)
    save_jsonl(tmp_path / "controls.jsonl.gz", [])
    totals = {s: dict.fromkeys(cc.CAMPS, 10) for s in ("pre", "post")}
    meta = dict(year=2017, speeches=totals, window=WINDOW, terms=TERMS, cues=sorted(CUE_TERMS))
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    evaluate(tmp_path, 2017, tmp_path)
    assert (tmp_path / "contexts_screened.jsonl.gz").is_file()
    terms = json.loads((tmp_path / "2017.json").read_text(encoding="utf-8"))["terms"]
    assert terms["공정"]["models"]["logit"]["pre_unseen"]["auc"] == 1
    assert not terms["공정"]["provisional_gate"]
    assert "skipped" in terms["책임"]
    with pytest.raises(ValueError):
        evaluate(tmp_path, 2022, tmp_path)
