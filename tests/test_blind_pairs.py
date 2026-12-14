"""Regression tests using fabricated contexts only."""
import csv
import gzip
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare import make_blind_pairs as bp  # noqa: E402

CON, DEM = bp.CAMPS


def context(seq, camp=CON, date="2017-05-09", **changes):
    return dict(dict(seq=seq, date=date, camp=camp, speaker=f"spk{seq}", conf="m1",
                     stratum="정무", kind="위원회", term="공정", tokens=["학교", "절차"], index=2),
                **changes)


def speech(row, text="학교의 공정한 절차가 중요합니다."):
    return dict(conf=row["conf"], seq=row["seq"], name="가라림", date=row["date"], text=text)


def write_jsonl(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv(path):
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def generate(folder, rows, raw=None, compressed=False, extra=()):
    path = folder / ("contexts.jsonl.gz" if compressed else "contexts.jsonl")
    source = folder / "speeches.jsonl.gz"
    write_jsonl(path, rows)
    write_jsonl(source, [speech(r) for r in rows] if raw is None else raw)
    out = folder / "blind"
    bp.main(["--contexts", str(path), "--speeches", str(source), "--out-dir", str(out), *extra])
    return (read_csv(out / "blind_pairs.csv"), read_csv(out / "private_key.csv"),
            json.loads((out / "summary.json").read_text(encoding="utf-8")))


def test_no_reuse_period_limits_and_deterministic_seed(tmp_path):
    rows = []
    for day in ("2016-05-10", "2017-05-09", "2017-05-10", "2018-05-09"):
        for camp in (CON, DEM, CON, DEM, CON, DEM):
            rows.append(context(len(rows), camp, day, conf=f"meeting{day}"))
    extra = ("--pairs-per-cell", "2", "--seed", "7")
    first = generate(tmp_path, rows, compressed=True, extra=extra)
    for day in ("2016-05-09", "2018-05-10", "2022-05-10"):
        rows.extend([context(999, CON, day), context(1000, DEM, day)])
    assert first == generate(tmp_path, rows, extra=extra)
    blind, key, info = first
    assert info["generated_pairs"] == len(blind) == len(key) == 8
    assert info["eligible_speeches"] == 24
    assert all(c["same_meeting"] == 2 and c["shortfall"] == 0 for c in info["cells"].values())
    assert {r["pair_id"] for r in blind} == {r["pair_id"] for r in key}
    used = set()
    for pair in key:
        assert pair["speaker_A"] != pair["speaker_B"]
        assert (pair["camp_A"] == pair["camp_B"]) == (pair["relation"] == "within")
        assert pair["conf_A"] == pair["conf_B"]
        for side in "AB":
            day = pair[f"date_{side}"]
            assert bp.START <= day < bp.END
            assert (day < bp.FLIP) == (pair["period"] == "pre")
            used.add((pair[f"conf_{side}"], pair[f"seq_{side}"]))
    assert len(used) == 16


def test_mask_names_status_dates_and_blank_ratings(tmp_path):
    rows = [context(1), context(2, DEM)]
    text = ("더불어민주당, 자유 한국당과 여야, 집권 여당과 야당 모두 가라림, 강 길 부 의원과 "
            "2017년 문재인 정부에서 공정한 정책을 펴야 합니다.")
    blind, key, info = generate(tmp_path, rows, [speech(r, text) for r in rows])
    assert len(blind) == len(key) == 1
    assert info["shortfall"] == 119
    assert set(blind[0]) == {"pair_id", "text_A", "text_B", *bp.RATINGS}
    assert all(blind[0][k] == "" for k in bp.RATINGS)
    for side in "AB":
        fragment = blind[0][f"text_{side}"]
        assert "【공정】한" in fragment and "〔가림〕" in fragment
        assert not any(s in fragment for s in ("민주당", "한국당", "여야", "여당", "야당",
                                                "가라림", "강 길 부", "문재인", "2017"))


def test_same_meeting_priority_fallback_and_partial_sample(tmp_path):
    rows = [context(1), context(2, DEM), context(3, conf="m2"), context(4, DEM, conf="m3"),
            context(5, conf="m4", stratum="법사"), context(6, DEM, conf="m5", kind="감사")]
    _, key, info = generate(tmp_path, rows)
    cell = info["cells"]["pre_between"]
    assert cell["same_meeting"] == cell["same_stratum_kind"] == 1
    assert cell["shortfall"] == 28 and len(key) == 2
    for pair in key:
        assert pair["stratum"] == "정무" and pair["kind"] == "위원회"
        assert (pair["conf_A"] == pair["conf_B"]) == (pair["match"] == "same_meeting")
    _, key, _ = generate(tmp_path, rows, extra=("--pairs-per-cell", "1"))
    assert len(key) == 1 and key[0]["match"] == "same_meeting"


def test_ambiguous_or_missing_join_and_same_speaker(tmp_path):
    rows = [context(1), context(2, speaker="spk1"), context(3), context(4), context(5),
            context(6), context(7), context(8)]
    raw = [speech(r) for r in rows[:3]]
    raw.extend([speech(rows[3], "공정과 공정성"), speech(rows[4], "절차만 남았습니다."),
                speech(rows[5]), speech(rows[5]), speech(context(7, date="2017-05-07"))])
    blind, key, info = generate(tmp_path, rows + [context(3, index=6)], raw)
    assert not blind and not key and info["eligible_speeches"] == 2
    assert info["excluded_speeches"] == dict(repeated_context=1, absent_or_repeated_surface=2,
                                              duplicate_source=1, date_mismatch=1, missing_source=1)


def test_term_selection_and_protect_completed_ratings(tmp_path):
    rows = [context(1, term="복지"), context(2, term="복지")]
    kwargs = dict(raw=[speech(r, "복지 사각지대") for r in rows], extra=("--term", "복지"))
    blind, _, _ = generate(tmp_path, rows, **kwargs)
    assert "【복지】" in blind[0]["text_A"]
    path = tmp_path / "blind" / "blind_pairs.csv"
    path.write_text("pair_id,meaning_0_4\nP00001,4\n", encoding="utf-8-sig")
    with pytest.raises(SystemExit):
        generate(tmp_path, rows, **kwargs)
    assert read_csv(path)[0]["meaning_0_4"] == "4"
