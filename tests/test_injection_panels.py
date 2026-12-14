from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.p3_compare import injection_corpus as corpus
from scripts.p3_compare import injection_prepare as prep
from scripts.p3_compare import injection_evaluate as ev


def test_sampling_deduplicates_and_uses_only_term21(monkeypatch):
    def rows(speeches, resolver, include_other):
        for i, (day,camp) in enumerate([("2020-05-29",0),("2020-05-30",1),("2024-05-29",0),
                                       ("2024-05-30",1),("2023-01-10",0)]):
            yield dict(date=day,camp=corpus.CAMPS[camp],conf=42,seq=i,stratum="교육"), (
                "홍길동 의원의 교육 제도 개선 계획을 함께 검토하겠습니다." if i != 4
                else "모든 분야별로 교육 정책의 개선 방안을 검토 중입니다.")
    monkeypatch.setattr(corpus,"PartyResolver",lambda: SimpleNamespace(by_name={("홍길동",21):[]}))
    monkeypatch.setattr(corpus,"_speeches",rows)
    counts = Counter()
    rows1 = list(corpus.samples(None, 5, counts))
    assert len(rows1) == 2 and "42:4" in {r["id"] for r in rows1}
    assert all("홍길동" not in r["text"] for r in rows1)
    assert counts["speeches_democratic"] == 2
    assert counts["speeches_conservative"] == 1
    assert rows1 == list(corpus.samples(None,5,Counter()))


def test_inventory_rejects_ambiguous_or_bound(tmp_path):
    path = tmp_path/"sample.gz"
    def row(i):
        return dict(text="책임 있는 정부의 장기적인 정책을 약속드립니다." + ("책임" if i==7 else ""),
                    tokens=["책임","정부","장기","정책","약속"],camp=corpus.CAMPS[1],stratum="회의",
                    hits=[dict(word="책임",independent=i!=6),dict(word="정책",independent=i<=2)])
    corpus.write_records(path, map(row,range(8)))
    counts, loc, strata = prep.inventory(path)
    assert counts["책임"] == 8 and len(strata) == 8
    assert loc == {"책임":[[],list(range(6))]}


def test_nested_injections_and_controls():
    docs = [dict(source=i,stratum="갑" if i < 32 else "을") for i in range(60)]
    job = {"A":list(range(20)), "B":list(range(20,40)),
           "near":{"contexts":list(range(40,50))},"random":{"contexts":list(range(50,60))}}
    c = ev.interventions(job,docs,.20)
    assert c["C1"] == job["B"] and c["C2"] == list(range(24,40))
    assert c["C3"] == list(range(22,40))
    assert c["near"] == c["C2"] + list(range(40,44))
    assert c["random"] == c["C2"] + list(range(50,54))
    assert len(list(ev.schedule([job],docs))) == 21
    for p in prep.LEVELS:
        s = ev.interventions(job,docs,p)
        assert len(s["near"]) == len(s["random"]) == 20
        assert s["near"][:len(s["C2"])] == s["C2"]
        assert len(s["C3"]) == 20-max(1,round(p*12))
    docs[40]["source"] = 39
    with pytest.raises(ValueError,match="distinct"):
        ev.interventions(job,docs,.20)
    with pytest.raises(ValueError,match="two strata"):
        ev.interventions(job,[dict(stratum=1)]*60,.20)


def test_lm_distances_equal_explicit_pairs():
    x = np.random.default_rng(1).standard_normal((12,8))
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    a,b = np.arange(4),np.arange(4,12)
    u,v = x[a].mean(0),x[b].mean(0)
    scores = ev.lm_scores(x,a,b)
    assert scores["apd"] == pytest.approx((1-x[a]@x[b].T).mean())
    assert scores["prt"] == pytest.approx(1-u@v/np.linalg.norm(u)/np.linalg.norm(v))
    with pytest.raises(ValueError,match="prototype"):
        ev.lm_scores(np.zeros_like(x),a,b)


def test_focus_alias_preserves_neighbours_not_incidental_counts(tmp_path):
    path = tmp_path/"data.gz"
    rows = [dict(id=i,word=w,tokens=["책임","정책","교육"],index=i,stratum="교육",source=i)
            for i,w in enumerate(["책임","정책"])]
    corpus.write_records(path,rows)
    docs,stoi = ev.documents(path,["책임","정책","교육"])
    assert list(docs[0]["ids"]) == [stoi["focus/책임"],1,2,-1,-1,-1]
    assert list(docs[1]["ids"]) == [0,stoi["focus/정책"],2,-1,-1,-1]
    rows[0]["tokens"].append("책임")
    corpus.write_records(path,rows)
    with pytest.raises(ValueError,match="Ambiguous"):
        ev.documents(path,[])


def test_exact_intervention_size(tmp_path):
    with pytest.raises(ValueError,match="multiple"):
        prep.prepare(tmp_path/"anything.gz",tmp_path,tmp_path,21,100)
