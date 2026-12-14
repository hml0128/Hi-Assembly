"""Boundaries use original turn indices, never speaker element numbers."""
import gzip
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from assembly.agenda_sections import bill_sections  # noqa: E402
from scripts.p1_collect.parse_minutes import parse  # noqa: E402


def heading(item, title, bill="PRC_X1"):
    return (f'<p class="tit_sm angun pl10"><a id="item{item}" '
            f'href="https://likms.assembly.go.kr/bill/billDetail.do?billId={bill}" '
            f'class="tit">{title}</a><a class="btn_move move">상정된 안건</a></p>')


def speech(item, role, text):
    return (f'<div id="spk_82" class="item{item} speaker spk_mem" data-mem_id="1" '
            f'data-name="가명" data-pos="{role}"><div class="talk">{text}</div></div>')


def test_numbered_anchor_and_original_seq_are_distinct():
    page = (
        speech(0, "의장", "개의합니다.")
        + heading(4, "3. 형사소송법 일부개정법률안(대안)(의안번호 2115407)")
        + '<p class="tit_sm taR">(14시03분)</p>'
        + speech(4, "의장", "의사일정 제3항 형사소송법 일부개정법률안(대안)을 상정합니다.")
        + speech(4, "의원", "의견입니다.")
        + heading(5, "o 5분자유발언")
        + speech(5, "의원", "다른 사안입니다.")
    )
    table = bill_sections(page, 123)
    assert list(table) == [1, 2]
    assert parse(page)[2]["text"] == "의견입니다."
    assert table[1] == table[2]
    assert table[1].key == "123:item4:PRC_X1"
    assert table[1].bill_number == "2115407"
    assert (table[1].start_seq, table[1].end_seq) == (1, 2)


def test_older_link_without_printed_bill_number_and_tag_boundary():
    page = (heading(1, "1. 특별법안(정부 제출)") + speech(1, "의장", "특별법안을 상정합니다.")
            + speech(0, "의원", "미분류") + speech(1, "의원", "표지 없이 재등장"))
    table = bill_sections(page, "old")
    assert list(table) == [0]
    assert table[0].bill_number is None
    assert table[0].key != bill_sections(page, "other")[0].key


@pytest.mark.parametrize("page", [
    speech(0, "위원", "감사 내용"),
    heading(1, "1. 예산안(의안번호 2117213)") + speech(1, "위원장", "예산안을 상정합니다."),
    heading(1, "1. 가법안") + heading(2, "2. 나법안") + speech(2, "의장", "나법안을 상정합니다."),
    heading(1, "1. 가법안") + speech(1, "의원", "가법안을 상정합니다."),
    heading(1, "1. 가법안") + speech(2, "의장", "가법안을 상정합니다."),
    heading(1, "1. 가법안") + speech(1, "의장", "나법안을 상정합니다."),
    heading(1, "1. 가법안") + speech(1, "의장", "의사일정 제2항 가법안을 상정합니다."),
    heading(1, "1. 가법안") + speech(1, "의장", "가법안을 일괄 상정합니다."),
    heading(1, "1. 가법안", "") + speech(1, "의장", "가법안을 상정합니다."),
    heading(1, "1. 가법안 본회의 부의의 건") + speech(1, "의장", "가법안을 상정합니다."),
])
def test_ambiguous_or_non_legislative_sections_are_not_matched(page):
    assert not bill_sections(page, "123")


@pytest.mark.parametrize("conf,first,last,number", [
    ("46552", 14, 116, "2115407"),
    ("47282", 11, 21, "2119727"),
])
def test_local_plenary_boundaries_if_available(conf, first, last, number):
    raw = ROOT / "data" / "raw" / f"{conf}.html.gz"
    if not raw.exists():
        pytest.skip("optional local Assembly HTML unavailable")
    with gzip.open(raw, "rt", encoding="utf-8") as f:
        page = f.read()
    table = bill_sections(page, conf)
    assert [k for k, v in table.items() if v.bill_number == number] == list(range(first, last + 1))
    assert "상정합니다" in parse(page)[first]["text"]
