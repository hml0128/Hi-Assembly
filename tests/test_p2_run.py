import json
import csv

import pytest

from scripts.p3_compare import p2_source as src, p2_contexts as ctx, p2_run as run
from scripts.p3_compare.injection_corpus import write_records


def test_source_reads_only_requested_term(tmp_path,monkeypatch):
    # Nothing from the other term is even opened to infer the speaker mapping.
    import sqlite3
    monkeypatch.setattr(src,"ROOT",tmp_path)
    for d in ("data/api","dataset/full_corpus/chunks","results/full_corpus"):
        (tmp_path/d).mkdir(parents=True)
    (tmp_path/"data/api/meetings.csv").write_text(
        "CONFER_NUM,DAE,DATE\n123,20,2017-01-01\n456,21,2022-01-01\n", encoding="utf-8")
    (tmp_path/"results/full_corpus/status.json").write_text(
        json.dumps(dict(published=True,unavailable_ids=[])),encoding="utf-8")
    base=tmp_path/"dataset/full_corpus"
    path=base/"chunks/123.jsonl.gz"
    write_records(path,[dict(conf="123",date="2017-01-01",dae="20",pos="위원")])
    db=sqlite3.connect(base/"index.sqlite")
    db.execute("CREATE TABLE cache(cid TEXT,info TEXT)")
    db.execute("INSERT INTO cache VALUES(?,?)",("123",json.dumps(dict(digest=src.digest(path)))))
    db.execute("INSERT INTO cache VALUES(?,?)",("456","not even json"))
    db.commit()
    db.close()
    paths,manifest,missing,stamp=src.source_files("F1")
    assert list(paths)==["123"] and not missing and len(stamp)==64
    assert len(list(src.members(paths,manifest,20)))==1
    with pytest.raises(ValueError):
        list(src.members(paths,manifest,21))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError,match="checksum"):
        src.source_files("F1")


def test_party_change_is_window_specific():
    def changed(day,kind="member"):
        return src.switched([dict(date=day,kind=kind,from_party="A",to_party="B")],
                            "2016-05-10","2018-05-10")
    assert changed("2016-05-10")
    assert changed("2016-12-27")
    assert not changed("2018-05-10")
    assert not changed("2016-12-27","party")
    assert not changed("2017-01-01","seat_gain")


def test_all_sensitivity_boundaries():
    r=dict(camp="other",wide="pro",date="2017-01-01",switcher=False)
    assert run.select(r,"wide")=="dem"
    assert run.select(r,"main") is None
    r.update(camp="con",wide="third",switcher=True)
    assert run.select(r,"stable") is None and run.select(r,"wide") is None
    assert run.select(r,"main")=="con"
    for day,expected in [("2016-12-08","con"),("2016-12-09",None),
                         ("2017-05-09",None),("2017-05-10","con")]:
        assert run.select(dict(r,date=day),"no_acting")==expected
    assert run.variants("F2")==["main","wide","stable"]


def test_batched_sentence_boundary_and_mask():
    class Analyzer:
        class Kiwi:
            def tokenize(self,parts):
                return (part.split() for part in parts)
        kiwi=Kiwi()
        def _morphs(self,parts):
            return [p.strip(".") for p in parts]
    sentences=list(ctx.segments([{"text":"앞 책임 〈정당〉 뒤. 다음 문장."},
                                 {"text":"〈여야〉 책임."}],Analyzer()))
    assert sentences==[(0,0,["앞","책임","〈정당〉","뒤"]),(0,1,["다음","문장"]),(1,0,["〈여야〉","책임"])]
    tokens=[str(i) for i in range(13)]+["책임","〈여야〉","가명","책임"]+["뒤"]*12
    windows=list(ctx.contexts(tokens,{"책임"},{"〈여야〉","가명"}))
    assert len(windows)==2
    assert windows[0][2]==tokens[3:13]+["뒤"]*7
    assert windows[1][2][-10:]==["뒤"]*10
    assert list(ctx.contexts(["불공정"],{"공정"},set()))==[]


def test_audit_compares_count_and_speakers_not_only_occurrences(tmp_path):
    spec={"words":[dict(term="책임",cells={"F1|con|pre":dict(usages=2,speakers=2),
                                       "F2|con|pre":dict(usages=99,speakers=99)})]}
    row=dict(term="책임",date="2017-01-01",camp="con",period="pre",speaker="x")
    p=tmp_path/"r.gz"
    write_records(p,[row,row])
    checked=ctx.counts_check([p],"F1",spec)
    assert checked["checked_cells"]==1
    assert checked["differences"][0]["actual"]==dict(usages=2,speakers=1)
    write_records(p,[row,dict(row,speaker="y")])
    assert not ctx.counts_check([p],"F1",spec)["differences"]
    with pytest.raises(ValueError,match="period"):
        ctx.counts_check([p],"F2",spec)


def test_fisher_excludes_controls_and_failed_items():
    def row(group,score,core=True):
        return dict(group=group,passed=score is not None,variant="main",core=core,
                    reversed=score<.5 if score is not None else None,post_accuracy=score)
    rows=[row("status",.49),row("status",.2,False),row("status",None),
          row("identity",.5),row("identity_security",.99),row("random",.1),row("control",.1)]
    a=run.compare_rates(rows,"main","analysis")
    assert (a["status_pass"],a["status_below"],a["identity_pass"],a["identity_below"])==(2,2,2,0)
    assert a["p"]==pytest.approx(1/3)
    b=run.compare_rates(rows,"main","core")
    assert b["status_pass"]==1
    assert run.compare_rates(rows[:2],"main","analysis")["p"] is None


def test_f2_run_marker_is_exclusive_and_persistent(tmp_path):
    f1=dict(flip="F1",protocol="a",versions=run.environment())
    with pytest.raises(ValueError):
        run.lock_test(tmp_path,tmp_path,"b",f1)
    with pytest.raises(ValueError,match="Version mismatch"):
        run.lock_test(tmp_path,tmp_path,"a",dict(f1,versions={"scikit-learn":"different"}))
    run.lock_test(tmp_path,tmp_path,"a",f1)
    with pytest.raises(FileExistsError):
        run.lock_test(tmp_path,tmp_path,"a",f1)


def test_kiwi_version_check_even_on_cache_hit(monkeypatch):
    monkeypatch.setattr(run,"version",lambda _: "unknown")
    with pytest.raises(ValueError,match="Kiwi"):
        run.environment()


@pytest.mark.parametrize(("flip","year"),[("F1",2017),("F2",2022)])
def test_mini_report_and_rows(tmp_path,flip,year):
    words=[dict(term=w,group=g,core=True) for w,g in [("책임","status"),("공정","identity")]]
    file=tmp_path/"shard.gz"
    rows=[]
    for w in words:
        for period in ("pre","post"):
            for i in range(30):
                camp=("con","dem")[i%2]
                reverse=w["term"]=="책임" and period=="post"
                rows.append(dict(term=w["term"],tokens=[("가","나")[(i+int(reverse))%2]],period=period,
                          camp=camp,wide=camp if camp=="con" else "pro",speaker=str(i),stratum="기획",
                          switcher=False,date=f"{year}-01-01",offset=1,sentence=0,conf="10",seq=i))
    write_records(file,rows)
    result=[run.score_word(w,group,v) for w,group in run.by_word([file],words,tmp_path)
            for v in run.variants(flip) if v!="no_acting"]
    assert result[0]["reversed"] and not result[-1]["reversed"]
    tests=[run.compare_rates(result,v,s) for v in ("main","wide","stable") for s in ("analysis","core")]
    run.write_results(tmp_path,dict(flip=flip,year=year,rows=result,tests=tests))
    assert len(list(csv.DictReader((tmp_path/"rows.csv").open(encoding="utf-8-sig"))))==6
    assert "책임" in (tmp_path/"report.html").read_text(encoding="utf-8")
    assert "speaker\"" not in (tmp_path/"summary.json").read_text(encoding="utf-8")
