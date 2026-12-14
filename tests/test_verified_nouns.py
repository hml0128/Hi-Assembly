"""Synthetic Korean sentences for the surface-edit gate."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("kiwipiepy")
from assembly.tokenizer import Tokenizer  # noqa: E402
from assembly.verified_nouns import analyze, coda, transplant  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer(num_workers=1)


@pytest.mark.parametrize("word, expected", [("경제", 0), ("법률", 1), ("정책", 2), ("끝", 2)])
def test_coda(word, expected):
    assert coda(word) == expected


@pytest.mark.parametrize("bad", ["", "abc", "ㄹ"])
def test_invalid_coda(bad):
    with pytest.raises(ValueError):
        coda(bad)


def test_mask_offsets_prefixes_and_duplicates(tokenizer):
    text = "〈정당〉의 비정규직 대책과 불공정 거래를 보고 〈여야〉 모두 복지를 논의하고 복지 정책을 세웁니다."
    tokens, hits = analyze(text, tokenizer)
    assert tokens == tokenizer(text)
    assert [h["start"] for h in hits if h["word"] == "복지"] == [
        text.index("복지"), text.rindex("복지")]
    assert not {"정규직", "공정"} & {h["word"] for h in hits}
    for h in hits:
        assert h["word"] == tokens[h["index"]] == text[h["start"]:h["end"]]


def test_bound_occurrences_are_not_candidates(tokenizer):
    text = "교육예산에 개발하면 발전을 예산편성 정당이 복지라도"
    tokens, hits = analyze(text, tokenizer)
    assert tokens == tokenizer(text)
    assert not any(h["independent"] for h in hits if h["word"] in {"교육", "예산", "개발", "편성"})
    assert all(transplant(text, h, "정책", tokenizer) is None
               for h in hits if not h["independent"])


@pytest.mark.parametrize("text,word,ok", [
    ("복지는 중요합니다.", "복지", True),
    ("정책으로 결정하다.", "정책", True),
    ("법률로 정합니다.", "법률", True),
    ("법률으로 정합니다.", "법률", False),
    ("복지으로 정합니다.", "복지", False),
    ("정책를 결정하다.", "정책", False),
    ("복지이 있다.", "복지", False),
    ("정책은 중요합니다.", "정책", True),
    ("이것은 복지입니다.", "복지", True),
    ("복지, 교육", "복지", True),
])
def test_boundaries_and_particles(tokenizer, text, word, ok):
    tokens, hits = analyze(text, tokenizer)
    assert tokens == tokenizer(text)
    found = [h for h in hits if h["word"] == word and h["independent"]]
    assert bool(found) == ok


def test_successful_replacement_uses_new_offsets(tokenizer):
    text = "〈여야〉 복지를 논의합니다."
    _, hits = analyze(text, tokenizer)
    hit = next(h for h in hits if h["word"] == "복지")
    changed, tokens, new = transplant(text, hit, "일자리", tokenizer)
    assert changed == "〈여야〉 일자리를 논의합니다."
    assert new["start"] == hit["start"] and new["end"] == hit["end"] + 1
    assert tokens == tokenizer(changed)
    assert new["independent"] and tokens[new["index"]] == "일자리"
    assert transplant(text, hit, "경제", tokenizer)
    assert transplant(text, hit, "정책", tokenizer) is None
    assert transplant(text, hit, "복지", tokenizer) is None
    assert transplant(text + " 경제", hit, "경제", tokenizer) is None
    assert transplant("다른 " + text, hit, "경제", tokenizer) is None


def test_reanalysis_rejects_institution_names(tokenizer):
    text = "복지를 논의합니다."
    _, hits = analyze(text, tokenizer)
    # Same vowel-final class as the donor, but this target is an NNP.
    assert transplant(text, hits[0], "보건복지부", tokenizer) is None


def test_reanalysis_rejects_resegmentation_near_mask(tokenizer):
    text = "〈여야〉가 복지를 논의합니다."
    _, hits = analyze(text, tokenizer)
    # In the pinned model, 가 changes to XPN and is glued to 일자리.
    assert transplant(text, hits[0], "일자리", tokenizer) is None
