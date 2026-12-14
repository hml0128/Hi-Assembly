from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare.agenda_data import choose_pairs, issue, fragment
from scripts.p3_compare.compare_agenda import group_metrics, summarize, MODELS, disjoint_contrasts
from scripts.p3_compare.encode_agenda import clear_context, target_indices


def test_narrow_issues_and_fixed_phrase():
    assert issue("44874", "카카오 보상 【책임】") == "카카오 서비스 장애"
    assert issue("44874", "카카오가 참여할 책임") is None
    assert issue("1", "이태원 지역의 책 임") is None
    assert issue("1", "이태원 사고 수습 책임") == "이태원 참사"
    assert issue("1", "치매 국가【책임】제") == "치매 국가책임제"
    assert issue("1", "사망진단서 작성의 책임") is None
    assert issue("40795", "사망진단서 작성의 책임") == "사망진단서 작성"


def test_marker_at_repetition_and_token_alignment():
    import re
    text = "책임 전가, 〈정당〉의 책임이다"
    doc = fragment(text, text.rindex("책임"), re.compile("가명"))
    plain, span = clear_context(doc)
    assert plain[span[0]:span[1]] == "책임" and span[0] == plain.rindex("책임")
    assert "정당" not in plain
    assert target_indices([(0,0), (0,2), (2,3), (3,7), (0,0)], (2,4)) == [2,3]
    with pytest.raises(ValueError):
        target_indices([(0,0), (0,2), (2,3)], (2,4))
    with pytest.raises(ValueError):
        clear_context("책임을 지다")


def test_pair_selection_excludes_self_and_single_camp():
    items = [dict(speaker=c+str(i), uid=c+str(i)+str(j), camp=c)
             for i in range(2) for c in ["democratic","conservative"] for j in range(2)]
    pairs = choose_pairs({"a":items, "b":items[:2]})
    assert pairs == choose_pairs({"b":items[:2], "a":items[::-1]})
    assert len(pairs) == 4 and all(g == "a" for g, *_ in pairs)
    assert all(a["speaker"] != b["speaker"] for _, _, a, b in pairs)
    assert len({tuple(sorted((a["speaker"],b["speaker"]))) for _, _,a,b in pairs}) == 4


def test_centroid_weights_and_undefined_within():
    rows = [dict(speaker=x, camp="democratic" if x == "a" else "conservative")
            for x in "abbc"]
    d = group_metrics(rows, np.array([[1.,0],[1.,0],[1.,0],[0,1]]))
    assert d["within_minus_between"] is None
    assert d["APD"] == pytest.approx(.5)
    assert d["PRT"] == pytest.approx(1-2**-.5)
    assert group_metrics(rows[:1], np.array([[1.,0]])) is None


def test_weight_each_meeting_equally_without_padding_unmatched_cells():
    def pair(g, rel, score):
        return dict(group=g, relation=rel, ai_a=score, ai_b=score, mean_score=score,
                    same_agenda=True, **dict.fromkeys(MODELS, score/4))
    rows = [pair("1","within",4), pair("1","between",2), pair("2","within",2),
            pair("2","within",2), pair("2","between",1), pair("3","between",1)]
    result = summarize(rows)
    assert set(result["matched_groups"]) == {"1","2"}
    assert result["meeting_balanced"]["within"]["mean_score"] == 3
    assert result["meeting_balanced"]["between"]["mean_score"] == 1.5
    assert summarize([])["meeting_balanced"] is None


def test_same_meeting_four_members_only():
    rows = [dict(pair_id=pid, group="same", relation=rel, mean_score=score)
            for pid, rel, score in [("a","between",3), ("b","within",2), ("c","within",4)]]
    members = {"a": {1,2}, "b": {2,3}, "c": {3,4}}
    assert disjoint_contrasts(rows, members) == [
        {"group":"same", "within":"c", "between":"a", "within_minus_between":1}]
    rows[2]["group"] = "other"
    assert not disjoint_contrasts(rows, members)
