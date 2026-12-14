"""Regression tests for speaker-balanced descriptive context distances."""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assembly.context_distances import context_distances  # noqa: E402


def row(camp, speaker, *tokens):
    return {"camp": camp, "speaker": speaker, "tokens": list(tokens)}


C, D = "conservative", "democratic"


@pytest.mark.parametrize("post_c, post_d, signed", [
    ("교육", "고용", 1.0),
    ("고용", "교육", -1.0),
    ("도로", "예산", 0.0),
])
def test_shared_coordinates_detect_preservation_reversal_and_rotation(post_c, post_d, signed):
    pre = [row(C, "a", "교육"), row(D, "b", "고용")]
    post = [row(C, "a", post_c), row(D, "b", post_d)]
    result = context_distances(pre, post)
    assert result["all"] == result["without_cues"]
    assert result["all"]["signed_cosine"] == pytest.approx(signed)
    for period in ("pre", "post"):
        assert result["all"][period]["prt"] == pytest.approx(1.0)
        assert result["all"][period]["apd"] == pytest.approx(1.0)


def test_pooled_idf_and_single_syllable_tokens():
    pre = [row(C, "a", "법", "쌀", "쌀"), row(D, "b", "법")]
    post = [row(C, "a", "법"), row(D, "b", "법")]
    result = context_distances(pre, post)["all"]
    # Raw counts (1, 2) and pooled document frequencies (4, 1).
    idf = 1 + math.log(5 / 2)
    distance = 1 - 1 / math.sqrt(1 + (2 * idf) ** 2)
    assert result["pre"]["prt"] == pytest.approx(distance)
    assert result["pre"]["apd"] == pytest.approx(distance)
    assert result["post"]["prt"] == pytest.approx(0)
    assert result["signed_cosine"] is None


def test_apd_matches_explicit_weighted_pairs_and_prt_uses_different_normalization():
    pre = [
        row(C, "a", "교육"), row(C, "a", "고용"), row(C, "c", "교육"),
        row(D, "b", "고용"), row(D, "d", "교육"), row(D, "d", "고용"),
    ]
    # Both speakers in each camp have equal weight. Repeated speeches
    # by 'a' and 'd' each take half of that speaker's share.
    left, right = [0.25, 0.25, 0.5], [0.5, 0.25, 0.25]
    brute_force = sum(
        wi * wj * (x["tokens"] != y["tokens"])
        for x, wi in zip(pre[:3], left)
        for y, wj in zip(pre[3:], right)
    )
    result = context_distances(pre, pre)["all"]
    assert result["pre"]["apd"] == pytest.approx(brute_force)
    # Means are (3/4, 1/4) and (1/4, 3/4), with squared norms 10/16.
    assert result["pre"]["prt"] == pytest.approx(1 - 6 / 10)
    assert result["pre"][C] == {"speeches": 3, "speakers": 2, "dropped_empty": 0}


def test_apd_can_be_positive_even_when_camp_means_coincide():
    rows = [row(camp, camp, word) for camp in (C, D) for word in ("교육", "고용")]
    result = context_distances(rows, rows)["all"]
    assert result["pre"]["prt"] == pytest.approx(0.0)
    assert result["pre"]["apd"] == pytest.approx(0.5)
    assert result["signed_cosine"] is None


def test_cue_filter_recounts_valid_speakers_and_handles_missing_cell():
    pre = [row(C, "a", "반대"), row(C, "b"), row(D, "c", "교육")]
    post = [row(C, "a", "찬성", "교육"), row(C, "b", "안/MAG"), row(D, "c", "고용")]
    result = context_distances(pre, post)
    assert result["all"]["pre"][C] == {"speeches": 1, "speakers": 1, "dropped_empty": 1}
    assert result["all"]["signed_cosine"] is not None
    stripped = result["without_cues"]
    assert stripped["pre"][C] == {"speeches": 0, "speakers": 0, "dropped_empty": 2}
    assert stripped["pre"]["prt"] is stripped["pre"]["apd"] is None
    assert stripped["post"][C] == {"speeches": 1, "speakers": 1, "dropped_empty": 1}
    assert stripped["post"]["apd"] == pytest.approx(1.0)
    assert stripped["signed_cosine"] is None
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("rows", [[], [row(C, "a")], [row(C, "a", "반대"), row(D, "b", "찬성")]])
def test_empty_vocabulary(rows):
    result = context_distances(rows, [])["without_cues"]
    assert result["signed_cosine"] is None
    for period in ("pre", "post"):
        assert result[period]["apd"] is result[period]["prt"] is None
    json.dumps(result, allow_nan=False)


def test_invalid_camp_and_raw_string_fail_loudly():
    with pytest.raises(ValueError, match="camp"):
        context_distances([row("other", "a", "예산")], [])
    with pytest.raises(ValueError, match="tokens"):
        context_distances([{**row(C, "a"), "tokens": "예산"}], [])
