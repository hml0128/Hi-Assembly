import pytest
from scripts.p3_compare.repeat_speakers import paired


def test_member_composition_is_fixed_and_draws_are_shared():
    pre = {(None,i,i%2):i for i in range(20)}
    post = {**pre,(None,21,1):100}
    check = paired(pre,post)
    assert check["speakers"] == 20 and check["post_minus_pre"]==0
    assert check["ci95"] == [0,0]


def test_paired_direction_and_missing_camp():
    pre = {(None,i,i%2):i%2 for i in range(20)}
    post = {k:-v for k,v in pre.items()}
    assert paired(pre,post)["ci95"] == pytest.approx([-1,-1])
    assert paired(pre,{k:v for k,v in post.items() if k[-1]})["pre"] is None
