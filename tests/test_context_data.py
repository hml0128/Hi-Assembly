"""Speech denominators, dated speaker joins and context extraction."""
import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assembly import context_data as data  # noqa: E402


def corpus(tmp_path, *speeches):
    path = tmp_path / "speeches.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for seq, speech in enumerate(speeches):
            row = {
                "conf": 123, "seq": seq, "date": "2017-06-01", "dae": "20",
                "kind": "상임위원회", "comm": "안전행정위원회",
                "photo": "BQS2021C", "pos": "위원", "text": "공정", **speech,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


@pytest.fixture
def tokenizer_stub(monkeypatch):
    seen = []

    def tokenize(text):
        seen.append(text)
        return text.split()

    monkeypatch.setattr(data, "StanceTokenizer", lambda num_workers: tokenize)
    return seen


def test_screen_only_removes_homonyms_for_fairness(tmp_path):
    texts = ["동북공정", "공정이 한 29% 진행", "공정별 화학물질", "공정이 다 끝났습니다",
             "공정한 절차로 처리", "공정과 정의", "공정 보도", "가공 공정한 계약"]
    path = corpus(tmp_path, *[{"text": t} for t in texts])
    rows = [{"conf": "123", "seq": i, "term": "공정"} for i in range(len(texts))]
    rows += [rows[0].copy(), {"conf": "123", "seq": 0, "term": "책임"}]
    kept, counts = data.screen_fairness(path, rows)
    assert kept == rows[4:8] + [rows[-1]]
    assert counts == {"removed_speeches": 4, "removed_mentions": 5}


def test_exposures_include_nonmatches_and_resolve_dated_camps(tmp_path, monkeypatch):
    path = corpus(
        tmp_path,
        {"text": "보고 사항"},
        {"date": "2017-03-01"},  # Same member before rejoining the main party.
        {"dae": "21", "date": "2023-06-01", "photo": "VRY5522V", "comm": "행정안전위원회"},
        {"pos": "장관"},
        {"photo": None},
        {"photo": None, "name": "송언석"},  # Not yet elected.
    )
    monkeypatch.setattr(data, "StanceTokenizer", lambda **kwargs: pytest.fail("unexpected Kiwi load"))
    rows = list(data.iter_exposures(path))
    assert rows[0] == {
        "date": "2017-06-01", "speaker": "BQS2021C", "camp": "conservative",
        "stratum": "행안", "kind": "상임위원회", "conf": "123", "seq": 0,
    }
    assert [(row["seq"], row["camp"], row["stratum"]) for row in rows] == [
        (0, "conservative", "행안"), (2, "democratic", "행안"),
    ]
    assert [row["camp"] for row in data.iter_exposures(path, include_other=True)] == [
        "conservative", "other", "democratic",
    ]


def test_join_learns_from_later_nonmatching_speech(tmp_path, tokenizer_stub):
    path = corpus(
        tmp_path, {"photo": None, "name": "김성태", "mem_id": "a"},
        {"mem_id": "a", "text": "위원회"}, {"pos": "장관"}, {"date": "2017-03-01"},
    )
    rows = list(data.iter_contexts(path, ["공정"]))
    assert tokenizer_stub == ["공정"]
    assert len(rows) == 1 and rows[0]["speaker"] == "BQS2021C"
    exposures = list(data.iter_exposures(path, include_other=True))
    rows = list(data.iter_contexts(path, ["공정"], include_other=True))
    assert [{k: r[k] for k in exposures[0]} for r in rows] == [exposures[0], exposures[2]]


def test_windows_filter_masks_names_and_repeated_targets(tmp_path, tokenizer_stub):
    path = corpus(tmp_path, {"text": "자유한국당 김성태 공정 절차 공정 안전 야당 복지"})
    rows = list(data.iter_contexts(path, ["공정", "복지", "공정", "자유"], window=3))
    assert [(r["term"], r["index"], r["tokens"]) for r in rows] == [
        ("공정", 2, ["절차", "안전"]),
        ("공정", 4, ["절차", "안전", "복지"]),
        ("복지", 7, ["공정", "안전"]),
    ]
    assert all(row["total_tokens"] == 8 for row in rows)


def test_fairness_exclusions_are_local(tmp_path, tokenizer_stub):
    path = corpus(tmp_path, {"text": (
        "제조 공정 생산공정 화학 공정 공사 공정 공정률 공정위 공정거래 공정거래위원회 "
        "공정 절차 불공정 공정한 거래"
    )})
    rows = list(data.iter_contexts(path, ["공정"]))
    assert tokenizer_stub[0].count("공정") == 3  # Exact target, negative prefix and adjective.
    assert len(rows) == 1 and "절차" in rows[0]["tokens"]


def test_input_validation(tmp_path):
    path = corpus(tmp_path, {})
    assert list(data.iter_contexts(path, [])) == []
    with pytest.raises(ValueError, match="window"):
        list(data.iter_contexts(path, ["공정"], window=-1))
    with pytest.raises(ValueError, match="terms"):
        list(data.iter_contexts(path, [""]))


def test_kiwi_exact_match_and_masking(tmp_path):
    pytest.importorskip("kiwipiepy")
    path = corpus(tmp_path, {"text": "자유한국당의 공정한 경쟁, 제조 공정, 공정거래위원회의 불공정 거래"})
    rows = list(data.iter_contexts(path, ["자유", "공정"]))
    assert [row["term"] for row in rows] == ["공정"]
    assert "경쟁" in rows[0]["tokens"]
    assert not {"〈정당〉", "〈여야〉", "공정"}.intersection(rows[0]["tokens"])


def test_controls_pair_once_per_term_and_keep_target_keys(tmp_path, tokenizer_stub, monkeypatch):
    path = corpus(
        tmp_path,
        {"text": "하나 둘 공정 셋 넷 공정"},
        {"text": "하나 둘 공정 셋 넷"},
        {"text": "하나 둘 자유 셋 넷"},
        {"text": "가 나 다 라 마"},
        {"text": "추가 바 사 아 자 차"},
        {"text": "공정 하나 둘 셋 넷"},
        {"text": "국민 복지 예산 삭감 대안"},
        {"photo": "JG77046J", "text": "다른 사람 예산 관련 발언"},
        {"pos": "장관", "text": "같은 사람 다른 역할 발언"},
        {"conf": 999, "text": "다른 회의 예산 관련 발언"},
    )
    rows = list(data.iter_contexts(path, ["공정", "자유"]))
    tokenizer_stub.clear()
    reads = []
    original = data._members

    def counted(path):
        reads.append(path)
        yield from original(path)

    monkeypatch.setattr(data, "_members", counted)
    controls = list(data.iter_controls(path, rows, ["공정", "자유", "복지"]))
    assert reads == [path]
    assert tokenizer_stub == ["가 나 다 라 마", "추가 바 사 아 자 차"]
    assert [(r["seq"], r["control_seq"]) for r in controls] == [(0, 4), (1, 3), (2, 3)]
    assert controls[0] == {**rows[0], "tokens": ["바", "사", "자", "차"], "control_seq": 4}
    assert controls[1]["tokens"] == controls[2]["tokens"] == ["가", "나", "라", "마"]
    assert rows[0]["tokens"] == ["하나", "둘", "셋", "넷"]
    assert controls == list(data.iter_controls(path, rows, ["공정", "자유", "복지"]))


def test_controls_require_substantive_turn_and_exact_visible_length(tmp_path, tokenizer_stub):
    path = corpus(
        tmp_path,
        {"text": "하나 둘 공정 셋 넷 다섯"},
        {"text": "하나 공정 둘"},
        {"text": "네 그렇습니다"},
        {"text": "가 나 다 김성태 라 마 여당"},
    )
    rows = list(data.iter_contexts(path, ["공정"]))
    controls = list(data.iter_controls(path, rows, ["공정"]))
    # A five-token context cannot fit in the four visible neighbors available.
    assert controls == [{**rows[1], "tokens": ["나", "라"], "control_seq": 3}]
    assert not list(data.iter_controls(path, rows, ["공정"], window=0))
