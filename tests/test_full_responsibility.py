"""Only synthetic meetings and a lightweight stand-in for Kiwi."""
import gzip
import json
import re
from types import SimpleNamespace

import pytest

from scripts.p3_compare import full_responsibility as fr
from assembly.agenda_sections import BillSection


def morphs(text):
    tokens = []
    for m in re.finditer(r"\S+", text):
        if m[0] == "무책임":
            tokens.append(SimpleNamespace(form="무", tag="XPN", start=m.start(), end=m.start()+1))
            tokens.append(SimpleNamespace(form="책임", tag="NNG", start=m.start()+1, end=m.end()))
        else:
            tokens.append(SimpleNamespace(form=m[0], tag="NNG", start=m.start(), end=m.end()))
    return tokens


@pytest.fixture
def engine():
    e = fr.Extractor.__new__(fr.Extractor)
    parties = {"S": "더불어민주당", "T": "국민의힘", "O": "무소속"}
    e.resolver = SimpleNamespace(by_key={(s, 21): {} for s in parties}, by_name={},
                                 party_on=lambda s, dae, date, main: parties[s])
    e.first, e.second = set(), set()
    e.names = re.compile("홍길동")
    e.excluded = {fr.TERM, fr.PARTY, fr.RULING, "홍길동"}
    e.signature = "fake"
    e.tokenizer = fr.StanceTokenizer.__new__(fr.StanceTokenizer)
    e.tokenizer.kiwi = SimpleNamespace(tokenize=morphs)
    return e


DAY = "2022-06-01"


def speech(seq, text, photo="S", **more):
    row = dict(conf="1", seq=seq, date=DAY, dae="21", kind="국회본회의", comm="본회의",
               photo=photo, mem_id=photo, pos="위원", text=text)
    return {**row, **more}


def chunk(root, cid, rows):
    dest = root / f"dataset/full_corpus/chunks/{cid}.jsonl.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dest


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize("day, expected", [
    ("2016-05-09", (None, None)), ("2016-05-10", (2017, "pre")),
    ("2017-05-10", (2017, "post")), ("2018-05-10", (None, None)),
    ("2021-05-10", (2022, "pre")), ("2022-05-10", (2022, "post")),
    ("2023-05-09", (2022, "post")), ("2023-05-10", (None, None)),
])
def test_period(day, expected):
    assert fr.study_period(day) == expected


def test_one_pass_masks_prefixes_and_filters(tmp_path, engine):
    value = "홍길동 더불어민주당 무책임 이태원 참사 책임 문제"
    path = chunk(tmp_path, "1", [
        speech(0, value, photo="", mem_id="S"), speech(1, "표결"),
        speech(2, "책임", photo="O"), speech(3, "책임", pos="장관"),
        speech(4, "치매 국가 책임 제"), speech(5, "무책임"),
    ])
    # A later non-target turn must still resolve an earlier speaker.
    row, second = engine.extract(path, "1", DAY, {})
    masked = fr._masked_text(value, DAY)
    words, indices, offsets = fr.analyze(masked, engine.tokenizer)
    assert words == engine.tokenizer(masked)
    assert indices == [words.index("책임")] and offsets == [masked.rindex("책임")]
    assert row["char_offset"] == offsets[0] and row["raw_char_offset"] == value.rindex("책임")
    assert row["tokens"] == ["무책임", "이태원", "참사", "문제"]
    assert row["speaker"] == "S" and row["camp"] == "democratic"
    assert row["type"] is None  # two literal occurrences, only one noun
    assert "홍길동" not in row["text"] and "민주당" not in row["text"]
    assert "【책임】" in row["text"] and row["mentions"] == 1
    assert second["type"] == "fixed" and second["candidate"]


def test_prior_exclusions_and_repetitions(tmp_path, engine):
    engine.first.add(("1", 0))
    engine.second.add(("1", 1))
    path = chunk(tmp_path, "1", [speech(0, "이태원 참사 책임"),
                                 speech(1, "무책임 책임 다시 책임", photo="T")])
    section = BillSection("1", "item1", "1.안전법안", "B", "987", 1, 1)
    old, new = engine.extract(path, "1", DAY, {1: section})
    assert old["type"] == "issue" and old["previous_review"] and not old["candidate"]
    assert old["group"] == "1/이태원 참사"
    assert new["previous_agenda"] and new["candidate"]
    assert new["bill_key"] == section.key and new["group"] == "1/987"
    assert new["type"] == "bill" and new["camp"] == "conservative"
    assert new["count"] == 2 and new["char_offsets"] == [4, 10]
    assert new["uid"] == "1:1:1"
    extra, = new["other_bill_occurrences"]
    assert extra["uid"] == "1:1:3" and extra["char_offset"] == 10
    assert extra["text"].endswith("다시 【책임】…")


def test_twelve_token_window(tmp_path, engine):
    many = " ".join(map(str, range(32)))
    path = chunk(tmp_path, "1", [speech(0, f"{many} 책임 {many}")])
    row, = engine.extract(path, "1", DAY, {})
    assert row["tokens"] == many.split()[-12:] + many.split()[:12]
    assert row["total_tokens"] == 65
    assert len(row["text"].split("【")[0]) <= 81


def prepare(root):
    for name in ("data/api", "data/raw", "results/full_corpus"):
        (root / name).mkdir(parents=True)
    (root / "data/api/meetings.csv").write_text(
        f"CONFER_NUM,DATE\n2,2019-01-01\n1,{DAY}\n", encoding="utf-8")
    for cid in ("1", "2"):
        (root / f"data/raw/{cid}.html.gz").write_bytes(gzip.compress(b"synthetic"))
    return chunk(root, "1", [speech(0, "사실 책임"), speech(1, "책임 엄중", photo="T")])


def finish(root, missing=None):
    missing = missing or []
    data = dict(published=True, total_meetings=2, parsed_meetings=2-len(missing),
                state="complete_with_unavailable" if missing else "complete",
                missing_ids=missing, unavailable_ids=missing)
    (root / "results/full_corpus/status.json").write_text(json.dumps(data), encoding="utf-8")
    (root / "data/speeches.jsonl.gz").write_bytes(gzip.compress(b"synthetic"))


def test_follow_resume_and_publish(tmp_path, engine, monkeypatch):
    prepare(tmp_path)
    work = tmp_path / "dataset/full_responsibility"
    calls = []

    def sections(html, cid):
        calls.append(cid)
        section = BillSection(cid, "item1", "1.안전법안", "B", None, 0, 1)
        return {0: section, 1: section}

    monkeypatch.setattr(fr, "bill_sections", sections)
    first = fr.run(tmp_path, engine=engine)
    assert first["processed_meetings"] == 1 and first["mentions"] == 2
    assert not first["published"] and not (work / "contexts.jsonl.gz").exists()

    def complete(interval):
        assert interval == 60
        chunk(tmp_path, "2", [speech(0, "책임", conf="2", date="2019-01-01")])
        finish(tmp_path)

    monkeypatch.setattr(fr.time, "sleep", complete)
    final = fr.run(tmp_path, follow=True, engine=engine)
    assert final["state"] == "complete" and final["published"]
    assert final["in_window"] == 1 and final["bills"] == 2
    assert records(work / "chunks/2.jsonl.gz") == []
    assert [r["conf"] for r in records(work / "bills.jsonl.gz")] == ["1", "2"]
    assert len(records(work / "contexts.jsonl.gz")) == 2
    report = json.loads((tmp_path / "results/full_responsibility/summary.json").read_text())
    assert report["groups_with_both_camps"] == {"bill": 1}
    assert len(report["by_cell"]) == 2
    again = fr.run(tmp_path, engine=engine)
    assert again["published"] and calls == ["1", "2"]


@pytest.mark.parametrize("case", ["missing", "duplicate", "changed", "conflict", "unavailable"])
def test_safe_completion(tmp_path, engine, case):
    prepare(tmp_path)
    work = tmp_path / "dataset/full_responsibility"
    output = work / "contexts.jsonl.gz"
    if case == "duplicate":
        chunk(tmp_path, "1", [speech(0, "책임"), speech(0, "책임")])
    fr.run(tmp_path, engine=engine)
    if case == "changed":
        (work / "chunks/1.jsonl.gz").write_bytes(b"damaged")
    if case == "conflict":
        output.write_bytes(b"keep")
    finish(tmp_path, [] if case == "missing" else ["2"])
    state = fr.run(tmp_path, engine=engine)
    if case == "unavailable":
        assert state["published"] and state["state"] == "complete_with_unavailable"
        assert len(records(output)) == 2
    else:
        assert not state["published"] and state["state"] == "incomplete"
        assert not (tmp_path / "results/full_responsibility/summary.json").exists()
        if case == "conflict":
            assert output.read_bytes() == b"keep"
        else:
            assert not output.exists()
