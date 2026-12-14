import pytest

from scripts.p3_compare.full_transfer import analysis, pair


def test_pair_validates_control_matches():
    a = dict(conf="a",term="책임",seq=1,tokens=["발표","제안"])
    rows = [a,dict(a,seq=2)]
    good = (1,3,["설명","정리"])
    controls = pair(rows,[("a",[good])])
    assert controls["a",1,"책임"]["control_seq"] == 3
    assert controls["a",1,"책임"]["tokens"] == good[-1]
    with pytest.raises(ValueError,match="Duplicate"):
        pair([a,a],[])
    for extra in [(2,3,good[2]),(2,4,["짧음"]),(2,2,good[2]),(1,6,good[2])]:
        with pytest.raises(ValueError,match="Invalid"):
            pair(rows,[("a",[good,extra])])


def test_fixed_sample_and_without_pilot_meetings():
    rows=[]
    for year in [2017,2022]:
        for period in ["pre","post"]:
            for i in range(12):
                camp = "conservative" if i%2 else "democratic"
                rows.append(dict(conf=str(year)+period+str(i//2),seq=i,term="책임",year=year,
                                 period=period,camp=camp,speaker=str(i),mentions=2,total_tokens=20,
                                 tokens=[camp,"자료","기획"]))
    result = analysis(rows,{},{"2017pre0","2022post1"},permutations=5)
    assert result["n_tests"] == 4
    for r in result["years"].values():
        assert r["outside_pilot"]["speeches"] == 22
        assert r["all"]["mentions"] == 48
        assert r["all"]["models"]["logit"]["pre_unseen"]["auc"] == 1
        assert "permutation" not in r["outside_pilot"]
        test = r["all"]["permutation"]["post_unseen"]
        assert test["p"] <= test["p_holm"] <= 1
