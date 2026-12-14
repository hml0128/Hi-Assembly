"""Synthetic final-context snapshots only; no minutes, models or crawler."""
import gzip
import json
import re

import pytest

from scripts.p3_compare import full_bill_pairs as bp
from scripts.p3_compare.rate_pairs import render


def speech(seq, speaker, camp="conservative", cid="31", bill="B1", day="2022-07-01", **kwargs):
    y, p = bp.study_period(day)
    return dict({
        "conf": cid, "seq": seq, "index": 2, "indices": [2, 9], "uid": f"{cid}:{seq}:2",
        "term": "책임", "date": day, "year": y, "period": p, "type": "bill", "camp": camp,
        "group": f"{cid}/{bill}", "bill_key": f"{cid}:item7:{bill}", "bill_id": bill,
        "speaker": speaker, "previous_review": False, "previous_agenda": False,
        "char_offset": 11, "text": "…홍길동 민주당 2022년 【책임】 문제…", "title": "TITLE_PRIVATE",
        "raw_text": "RAW_PRIVATE", "other_bill_occurrences": [{"text": "SECOND_PRIVATE"}],
    }, **kwargs)


@pytest.fixture
def paths(tmp_path, monkeypatch):
    work = tmp_path / "dataset/full_responsibility"
    out = tmp_path / "results/full_responsibility"
    api = tmp_path / "data/api"
    for folder in (work, out, api):
        folder.mkdir(parents=True)
    (api / "members.csv").write_text("dae,name,name_hanja\n21,홍길동,\n", encoding="utf-8")
    monkeypatch.setattr(bp, "member_pattern", lambda names: re.compile("|".join(names)))
    return work, out


def publish(paths, rows):
    work, out = paths
    source = work / "contexts.jsonl.gz"
    with gzip.open(source, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    status = dict(published=True, state="complete", speeches=len(rows), contexts_sha256=bp.sha(source))
    (out / "status.json").write_text(json.dumps(status), encoding="utf-8")


def test_rematch_first_turn_masking_and_stats(tmp_path, paths):
    work, out = paths
    rows = [
        speech(0, "C1", previous_review=True, candidate=False),
        speech(1, "C1", text="…개정안의 【책임】 조건…"), speech(2, "C2"),
        speech(3, "D1", "democratic"), speech(4, "D2", "democratic", previous_agenda=True),
        speech(5, "D3", "democratic", previous_review=None),
        speech(6, "D4", "democratic", bill="B2"),
        speech(7, "C3", cid="32", bill="B2"),
        speech(8, "D5", "democratic", type="fixed"), speech(9, "D6", "democratic", type="issue"),
        speech(10, "C4", day="2017-05-09", cid="34", group="34/987", bill_number="987"),
        speech(11, "D7", "democratic", day="2017-05-09", cid="34", group="34/987", bill_number="987"),
    ]
    publish(paths, list(reversed(rows)))
    stats = bp.run(tmp_path)
    total = stats["all"]["total"]
    assert total["speeches"] == 10 and total["meeting_bills"] == 4
    assert total["both_camps"] == 2 and total["pairs"] == 3
    assert total["possible_speaker_combinations"] == 7 and total["speaker_slots"] == 9
    assert [c["pairs"] for c in stats["all"]["by_cell"]] == [1, 0, 0, 2]
    assert [c["pairs"] for c in stats["new"]["by_cell"]] == [1, 0, 0, 1]
    assert stats["audit"]["previously_reviewed"] == 2
    assert stats["audit"]["unknown_review_status"] == 1
    members = {r["uid"]: r for r in rows}
    for name, n in (("all", 3), ("new", 2)):
        folder = work / "bill_pairs" / name
        blind = folder / "blind_pairs.csv"
        assert "【책임】" in render(blind)
        key = bp.read_csv(folder / "pair_key.csv")
        assert len(key) == n
        seen = set()
        for pair in key:
            a, b = [members[pair["uid_"+side]] for side in "AB"]
            assert a["camp"] != b["camp"] and pair["relation"] == "between"
            assert a["group"] == b["group"] == pair["group"]
            for r in (a, b):
                item = r["group"], r["speaker"]
                assert item not in seen
                seen.add(item)
                if name == "new":
                    assert r["previous_review"] is False and r["previous_agenda"] is False
                elif r["speaker"] == "C1":
                    assert r["seq"] == 0
        assert "2022" not in blind.read_text(encoding="utf-8-sig")
        for word in ("홍길동", "민주당", "RAW_PRIVATE", "SECOND_PRIVATE",
                     "TITLE_PRIVATE", "conservative", "democratic", "34/987"):
            assert word not in blind.read_text(encoding="utf-8-sig")
            assert word not in (out / "bill_pairs.json").read_text()
    assert bp.run(tmp_path) == stats


def test_filter_before_speaker_selection(tmp_path, paths):
    work, _ = paths
    publish(paths, [speech(0, "C1", previous_agenda=True), speech(1, "C1"),
                    speech(2, "D1", "democratic")])
    bp.run(tmp_path)
    for name, seq in (("all", 0), ("new", 1)):
        pair, = bp.read_csv(work / f"bill_pairs/{name}/pair_key.csv")
        assert {pair["uid_A"], pair["uid_B"]} == {f"31:{seq}:2", "31:2:2"}


def test_speaker_usage_is_local_to_meeting_bill(tmp_path, paths):
    rows = [speech(0, "C1"), speech(1, "D1", "democratic"), speech(2, "C1", bill="B2"),
            speech(3, "D1", "democratic", bill="B2"), speech(4, "C1", cid="41"),
            speech(5, "D1", "democratic", cid="41")]
    publish(paths, rows)
    total = bp.run(tmp_path)["all"]["total"]
    assert total["paired_speakers"] == 2 and total["pairs"] == 3
    assert total["paired_meetings"] == 2


@pytest.mark.parametrize("change", [
    {"text": None}, {"text": "raw minutes"}, {"text": "…" + "x"*81 + "【책임】…"},
    {"text": "…【책임】 / 【책임】…"}, {"indices": [0, 2]}, {"char_offset": None},
    {"speaker": "NaN"}, {"speaker": None}, {"camp": None}, {"bill_id": None},
    {"bill_key": "99:item1:B1"}, {"period": "pre"}, {"group": "31/not_a_bill"},
])
def test_untrusted_input(change):
    assert bp.select(speech(0, "S") | change, re.compile("홍길동")) is None


def test_conflicting_camp_no_pair(tmp_path, paths):
    work, _ = paths
    publish(paths, [speech(0, "S"), speech(1, "S", "democratic"),
                    speech(2, "T", "democratic"), speech(3, "U", text=None)])
    stats = bp.run(tmp_path)
    assert stats["audit"]["conflicting_camp_speeches"] == 2
    assert stats["audit"]["invalid_or_missing"] == 1
    assert stats["all"]["total"]["pairs"] == 0
    assert bp.read_csv(work / "bill_pairs/all/blind_pairs.csv") == []


@pytest.mark.parametrize("problem", ["hash", "status", "duplicate", "no_publication"])
def test_skip_partial_bad_or_duplicate(tmp_path, paths, problem):
    work, out = paths
    if problem != "no_publication":
        r = speech(1, "S")
        publish(paths, [r, r] if problem == "duplicate" else [r])
        if problem == "hash":
            (work / "contexts.jsonl.gz").write_bytes(b"changed")
        if problem == "status":
            (out / "status.json").write_text('{"state":"collecting"}')
    with pytest.raises(ValueError):
        bp.run(tmp_path)
    assert not (out / "bill_pairs.json").exists()
    assert not (work / "bill_pairs").exists()


def test_wait_then_preserve_ratings(tmp_path, paths, monkeypatch):
    work, out = paths

    def finish(interval):
        assert interval == 60
        publish(paths, [speech(0, "C1"), speech(1, "D1", "democratic")])

    monkeypatch.setattr(bp.time, "sleep", finish)
    assert bp.run(tmp_path, follow=True)["new"]["total"]["pairs"] == 1
    target = work / "bill_pairs/new/blind_pairs.csv"
    target.write_bytes(b"existing user ratings")
    with pytest.raises(FileExistsError):
        bp.run(tmp_path)
    assert target.read_bytes() == b"existing user ratings"
