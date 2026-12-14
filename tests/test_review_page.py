"""Check the offline review page with synthetic ratings and fragments."""
from pathlib import Path
import re
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare.review_page import build_page  # noqa: E402


def sample(first="3", second="3"):
    rating = dict(pair_id="P00001", meaning_0_4=first, same_topic="동일 안건",
                  stance_A="찬성", stance_B="반대", criterion_A="의무", criterion_B="역할")
    return dict(pair_id="P00001", text_A="…가림〕이 【책임】을 진다…", text_B="…【책임】이 없다. 〔가…",
                period="pre", relation="between", reviewer_a=rating,
                reviewer_b=dict(rating, meaning_0_4=second, criterion_A="책무"),
                mean_score=3.0, tfidf_cosine=0.1257, without_cues_cosine=None, margin_gap=1.7392)


def test_report_values_and_blind_fragments():
    rows = [dict(sample(), pair_id=f"P{i:05d}") for i in range(1, 21)]
    page = build_page(rows)
    assert "2017년 정권 교체 전후 ‘책임’ 20쌍" in page
    assert "사람 평가를 포함하지 않습니다" in page and "동일한 모델" in page
    assert page.count("<article ") == 20 and page.count('data-same="1"') == 20
    assert "교체 전 · 다른 진영" in page and "P00020" in page
    assert "…〔가림〕이 <mark>책임</mark>" in page and "없다. 〔가림〕…" in page
    assert all(x in page for x in ("의무", "역할", "책무", "반대", "찬성"))
    assert re.findall(r"<dd>([^<]+)</dd>", page)[:4] == ["3.0", "0.126", "—", "1.739"]


@pytest.mark.parametrize("scores,check", [(("3", "3"), 0), (("2", "4"), 1),
                                           (("0", "0"), 1), (("4", "0"), 1)])
def test_filter_tags_and_missing_scores(scores, check):
    row = sample(*scores)
    row["reviewer_a"]["same_topic"] = "불명"
    row.update(period="post", relation="within", mean_score=None, tfidf_cosine=None)
    page = build_page([row])
    assert f'data-check="{check}"' in page
    assert 'data-same="0"' in page and 'data-topic="1"' in page
    assert "교체 후 · 같은 진영" in page and page.count("<dd>—</dd>") == 3
    if "0" in scores:
        assert "판단 유보" in page


def test_no_source_identifiers_or_raw_html():
    row = sample()
    attack = '</script><img src=x onerror=alert(1)>'
    row.update(text_A=attack, conf="private_meeting", speaker="hidden_speaker")
    row["reviewer_a"]["criterion_A"] = attack
    row["reviewer_b"]["extra"] = "unrelated_metadata"
    page = build_page([row])
    assert page.count("&lt;img") == 2 and page.count("</script>") == 1
    assert all(x not in page for x in ("private_meeting", "hidden_speaker", "unrelated_metadata",
                                       "<img", "fetch(", "innerHTML", "https://", "http://"))
    assert "default-src 'none'" in page
