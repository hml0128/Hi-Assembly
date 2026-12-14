from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from assembly.context_permutation import randomization_check
from scripts.p3_compare.check_permutations import adjust


def test_scramble_respects_membership_and_reversals():
    speeches = [dict(speaker=f"{c}-{i}", camp=c, tokens=[c]) for i in range(10)
                for c in ["conservative", "democratic"]]
    post = [dict(r, tokens=[speeches[i ^ 1]["camp"]]) for i, r in enumerate(speeches)]
    result = randomization_check(speeches, post, 9)
    assert result["movable_speakers"] == 20
    assert result["pre_unseen"]["auc"] == 1
    assert result["post_unseen"]["auc"] == 0
    assert result == randomization_check(speeches, post, 9)
    assert 0.1 <= result["post_unseen"]["p"] <= 1
    assert "post_unseen" not in randomization_check(speeches, [], 1)
    assert randomization_check([], [], 9) == {}
    with pytest.raises(ValueError):
        randomization_check(speeches, post, 0)


def test_holm():
    tests = [{"p": p} for p in (0.05, 0.02, 0.01, 0.03)]
    adjust(tests)
    assert [a["p_holm"] for a in tests] == pytest.approx([0.06, 0.06, 0.04, 0.06])
