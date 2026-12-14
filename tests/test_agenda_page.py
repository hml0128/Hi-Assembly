"""No corpus, keys, inference or network required."""
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare.agenda_page import build_page  # noqa: E402


def sample(i, kind="issue", scores=("3", "3"), title="예시 사건"):
    review = dict(pair_id=f"P{i:05d}", same_topic="동일 안건", stance_A="반대", stance_B="혼합",
                  criterion_A="업무의 범위", criterion_B="공직자의 역할")
    return dict(pair_id=review["pair_id"], text_A="…가림〕이 【책임】을 지다…", text_B="…【책임】이 없다. 〔…",
                year=2017 if i % 2 else 2022, period="pre" if i % 2 else "post",
                relation="within" if i % 2 else "between", title=title, type=kind,
                reviewer_a=dict(review, meaning_0_4=scores[0]),
                reviewer_b=dict(review, meaning_0_4=scores[1], criterion_A="소관 업무"),
                mean_score=None if "0" in scores else sum(map(int, scores))/2,
                tfidf=0.1257, char=None, base=-0.2501, tuned=0.7521)


def test_totals_filters_and_score_labels():
    rows = [sample(1, "bill"), sample(2, scores=("0", "0")),
            sample(3, "fixed", ("3", "4"), title="치매 국가책임제")]
    rows[0]["reviewer_b"]["same_topic"] = "다른 분야"
    html = build_page(rows)
    assert "두 AI 모두 동일 안건 판정<strong>2 / 3쌍" in html
    assert "의미 점수 불일치·유보<strong>2쌍" in html
    cards = re.findall(r"<article [^>]+>", html)
    assert sum('data-same="1"' in tag for tag in cards) == 2
    assert sum('data-check="1"' in tag for tag in cards) == 2
    assert html.count('>예시 사건</option>') == 1
    for label in ("2017년 교체 전 · 같은 진영", "2022년 교체 후 · 다른 진영", "공식 단일 법안 토론",
                  "동일 사건 후보", "제도명 · 치매 국가책임제", "의미 판단 유보", "의미 점수 불일치",
                  "소관 업무", "공직자의 역할", "업무의 범위", "반대", "혼합", "〔가림〕"):
        assert label in html
    assert re.findall(r"<dd>(.*?)</dd>", html)[:4] == ["0.126", "—", "-0.250", "0.752"]
    assert html.count("<mark>책임</mark>") == 6 and "평균 3.5" in html


def test_37_pairs_and_empty():
    html = build_page(sample(i) for i in range(1, 38))
    assert html.count("<article ") == 37 and "국회 발언 37쌍" in html
    assert "같은 발언 문맥" in html and "사람 평가는 포함하지 않습니다" in html
    assert "0 / 0쌍" in build_page([])


def test_untrusted_content_is_escaped_and_extra_fields_omitted():
    attack = '</option><img src=x onerror=alert(1)>{count}</script>'
    row = sample(1, title=attack)
    row.update(text_B=attack, speaker="hidden_speaker")
    row["reviewer_a"].update(criterion_A=attack, conf="hidden_id")
    html = build_page([row])
    assert html.count("&lt;img") == 4 and html.count("{count}") == 4
    assert html.count("</script>") == 1 and "default-src 'none'" in html
    assert not any(s in html for s in ("<img", "hidden_id", "hidden_speaker", "innerHTML", "fetch(", "https://"))


@pytest.mark.skipif(not shutil.which("node"), reason="Optional Node.js check")
def test_filter_intersections_and_single_navigation():
    js = build_page([sample(1), sample(2)]).split("<script>")[1].split("</script>")[0]
    stub = """
const assert=require('node:assert/strict');
const testCards=[{dataset:{same:'1',check:'0',agenda:'0',year:'2017'}},
                 {dataset:{same:'0',check:'1',agenda:'1',year:'2022'}}];
const selects=[{id:'agenda',value:''},{id:'year',value:''}];
const modes=['all','same','check'].map(mode=>({dataset:{mode},setAttribute(){}}));
const elements={};
const document={querySelectorAll:k=>k==='article'?testCards:k==='select'?selects:modes,
  getElementById:id=>elements[id]??={setAttribute(){},scrollIntoView(){}},addEventListener(){}};
"""
    checks = """
assert.equal(active.length,2);
el('focus').onclick();assert(testCards[1].hidden);
el('next').onclick();assert(testCards[0].hidden && !testCards[1].hidden);
modes[1].onclick();assert.equal(active.length,1);assert(!testCards[0].hidden);
selects[0].value='1';selects[0].onchange();assert.equal(active.length,0);assert(!el('empty').hidden);
modes[2].onclick();assert.equal(active[0],testCards[1]);
modes[0].onclick();el('focus').onclick();assert(testCards.every(c=>!c.hidden));
"""
    subprocess.run([shutil.which("node"), "-"], input=stub + js + checks,
                   encoding="utf-8", check=True, timeout=10)
