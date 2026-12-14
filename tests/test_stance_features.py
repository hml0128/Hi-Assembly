"""Comparison features for masked Assembly speeches."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assembly.stance_features import CUE_TERMS, StanceTokenizer, split_cues  # noqa: E402
from assembly.tokenizer import Tokenizer  # noqa: E402


def test_partition_preserves_order_and_repetition():
    tokens = ["찬성", "교육", "반대", "않다", "예산", "찬성", "교육"]
    original = tokens.copy()
    assert split_cues(tokens) == (["찬성", "반대", "않다", "찬성"], ["교육", "예산", "교육"])
    assert tokens == original


def test_match_whole_tokens_only():
    other = ["반대편", "공정", "불공정", "불평등", "〈정당〉", "〈여야〉", "안", "못"]
    assert split_cues(other) == ([], other)
    assert split_cues(["안/MAG", "못/MAG"]) == (["안/MAG", "못/MAG"], [])


def test_empty_context_and_frozen_dictionary():
    assert split_cues([]) == ([], [])
    assert isinstance(CUE_TERMS, frozenset)
    assert split_cues(iter(sorted(CUE_TERMS))) == (sorted(CUE_TERMS), [])


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("kiwipiepy")
    return StanceTokenizer(num_workers=1)


def test_negative_auxiliary_would_be_lost_by_content_filter(tokenizer):
    text = "이 절차는 공정하지 않습니다."
    morphs = tokenizer.kiwi.tokenize(text)
    assert "않다" not in Tokenizer._morphs(tokenizer, morphs)
    cues, rest = split_cues(tokenizer(text))
    assert "않다" in cues and "공정" in rest


@pytest.mark.parametrize("text, expected", [
    ("제안에 반대하지 않습니다.", ["반대", "않다"]),
    ("이 정책은 대안이 아닙니다.", ["아니다"]),
    ("의견에 동의하지 못합니다.", ["동의", "못하다"]),
    ("찬성하지만 우려가 있습니다.", ["찬성", "지만/EC", "우려"]),
    ("반대하지 말아야 합니다.", ["반대", "말다"]),
    ("대책을 안 세웠습니다.", ["안/MAG"]),
    ("내용을 못 봤습니다.", ["못/MAG"]),
    ("이 안에 대해 의견을 주세요.", []),
])
def test_markers_in_context(tokenizer, text, expected):
    assert split_cues(tokenizer(text))[0] == expected


def test_adjective_and_negation_in_contrast(tokenizer):
    cues, rest = split_cues(tokenizer("그러나 제안은 적절하지 않다."))
    assert rest == ["제안"]
    assert cues in (["그러나", "적절하다", "않다"], ["그러나", "적절", "않다"])


def test_preserves_masks_dictionary_prefix_and_boundaries(tokenizer):
    first, second = tokenizer.segments("〈정당〉은 불공정 거래에 반대합니다. 〈여야〉와 공정거래위원회의 협의")
    assert "〈정당〉" in first and "불공정" in first and "반대" in first
    assert "〈여야〉" in second and "공정거래위원회" in second
    assert "공정" not in first + second
