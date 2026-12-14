"""Identify separately tabled legislative bills in the Assembly HTML viewer.

The parser's seq counts speaker blocks from zero. HTML spk_N uses a different
counter, and itemN is a navigation anchor, not necessarily agenda number N.
An item may cover a long joint debate, including several bills. Do not use an
item class alone, a common budget title, or an entire audit as a topic match.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class BillSection:
    conf: str
    item: str
    title: str
    bill_id: str
    bill_number: str | None
    start_seq: int
    end_seq: int  # inclusive

    @property
    def key(self) -> str:
        return f"{self.conf}:{self.item}:{self.bill_id}"


# Same speaker header as scripts/p1_collect/parse_minutes.py SPK, retaining the
# class prefix its parser discards. Never infer seq from the numeric HTML id.
_SPEAKER = re.compile(
    r'<div id="spk_\d+" class="([^"]*)speaker [^"]*" data-mem_id="[^"]*" '
    r'data-name="[^"]*" data-pos="([^"]*)">'
)
_HEADING = re.compile(r'<p class="tit_sm angun\b[^"]*">(.*?)</p>', re.S)
_ANCHOR = re.compile(r'\s*<a id="(item\d+)"([^>]*)>(.*?)</a>', re.S)
_BILL = re.compile(r'href="https?://likms\.assembly\.go\.kr/bill/billDetail\.do\?billId=([A-Za-z0-9_]+)"')
_TITLE = re.compile(r"(\d+)\.(.+?법(?:률)?안)(?:\([^)]*\))*")
_CHAIRS = {"의장", "부의장", "위원장", "위원장대리", "위원장직무대리"}


def _text(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def bill_sections(page: str, conf: str | int) -> dict[int, BillSection]:
    """Map original seq to a verified single-bill section, omitting all ambiguous turns.

    Require a single official linked bill heading, matching speaker class and
    chair's announcement of that bill. A result attests the parliamentary
    section only: a speaker may still digress or discuss a related amendment.
    """
    if "billDetail.do?billId=" not in page:
        return {}
    turns = list(_SPEAKER.finditer(page))
    headings = list(_HEADING.finditer(page))
    result = {}
    h = 0
    for seq, turn in enumerate(turns):
        first = h
        while h < len(headings) and headings[h].start() < turn.start():
            h += 1
        # Consecutive headings before one speaker are often tabled en bloc.
        if h - first != 1 or turn[2] not in _CHAIRS:
            continue
        anchor = _ANCHOR.match(headings[first][1])
        if not anchor or turn[1].split() != [anchor[1]]:
            continue
        link = _BILL.search(anchor[2])
        title = _text(anchor[3])
        law = _TITLE.fullmatch(title.replace(" ", ""))
        if not link or not law:
            continue
        boundary = headings[h].start() if h < len(headings) else len(page)
        stop = min(boundary, turns[seq + 1].start()) if seq + 1 < len(turns) else boundary
        opening = _text(page[turn.end():stop].split('<div class="talk">', 1)[-1]).replace(" ", "")
        number, name = law.groups()
        if not re.match(rf"^(?:의사일정제{number}항)?{re.escape(name)}(?:\(대안\))?[을를]상정합니다", opening):
            continue
        end = seq
        while end + 1 < len(turns) and turns[end + 1].start() < boundary:
            if turns[end + 1][1].split() != [anchor[1]]:
                break
            end += 1
        bill_no = re.search(r"의안번호\s*(\d+)", title)
        section = BillSection(str(conf), anchor[1], title, link[1], bill_no[1] if bill_no else None, seq, end)
        result.update(dict.fromkeys(range(seq, end + 1), section))
    return result
