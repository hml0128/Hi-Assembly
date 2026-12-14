"""P2 report rendering checks using fabricated scores only."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare.p2_report import build_page, main, render


def sample():
    data = dict(year=2017,flip="F1",rows=[],tests=[],private="NEVER-PUBLISH")
    for v in ("main","stable"):
        def row(term,group,pre,post,core):
            return dict(term=term,group=group,pre_accuracy=pre,post_accuracy=post,core=core,
                        n_pre=1000,n_post=1234,variant=v,passed=pre is not None and pre>=.55,
                        reversed=post<.5 if post is not None else None,
                        post_balanced_accuracy=.502 if post is not None else None,private="SECRET")
        data["rows"].extend([
            row("가","status",.55,.5,True),
            row("나","status",.68,.4999,False),
            row("다","identity_security",.68,.45,True),
            row("라","identity",.71,None,True),
            row("마","identity",.5497,None,False),
            row("바","control",.81,.33,False),
            row("사","random",None,None,False)
        ])
        for subset in ("analysis","core"):
            data["tests"].append(dict(variant=v,subset=subset,status_pass=1 if subset=="core" else 2,
                                      status_below=0 if subset=="core" else 1,identity_pass=1,
                                      identity_below=1,p=.0008 if subset=="core" else .642))
    return data


def test_group_counts_and_correct_rounding():
    page = build_page(sample())
    assert "1 / 2" in page and "1 / 1" in page and "0 / 1" in page
    assert "양측 검정 p값 0.642" in page and "양측 검정 p값 &lt;0.001" in page
    assert "계산할 수 없는 단어는 분모에서 뺐습니다" in page
    assert page.count('class="track"')==14
    assert page.count('<circle')==12 and page.count('<path')==8
    assert '1,000 → 1,234' in page and "0.502" in page
    assert "&lt;0.500" in page and "&lt;0.550" in page
    assert page.count("기준 미달")==2 and page.count("평가 불가")==4
    assert "F1 · 2017년 탐색" in page
    assert '2022년 교체에 대한 시험 결과가 없습니다.' in page


def test_f2_has_separate_title():
    data = dict(sample(),year=2022,flip="F2")
    page = build_page(data)
    assert "F2 · 2022년" in page and "2017" not in page


def test_offline_escaped_and_no_extra_data():
    data = sample()
    data["rows"][0]["term"] = '</b><script>alert("hello")</script>'
    page=build_page(data)
    assert "&lt;script&gt;alert(&quot;hello&quot;)" in page
    assert page.count("<script>")==1 and "SECRET" not in page and "NEVER-PUBLISH" not in page
    assert "src=" not in page and "fetch(" not in page
    assert "default-src 'none'" in page


def test_no_usable_test_words_keeps_zero_distinct_from_missing():
    data = sample()
    for r in data["rows"]:
        r.update(pre_accuracy=None,post_accuracy=None,passed=False,reversed=None)
    for t in data["tests"]:
        t.update(status_pass=0,status_below=0,identity_pass=0,identity_below=0,p=None)
    page = build_page(data)
    assert "0 / 0" in page and "산출 불가" in page and "검정값 산출 불가" in page
    assert "0.0%" not in page


@pytest.mark.parametrize("error",["number","threshold","reverse","counts","year","type","duplicate","test","variant"])
def test_invalid_data(error):
    data = sample()
    row = data["rows"][0]
    if error=="number":
        row["post_accuracy"]=float("nan")
    elif error=="threshold":
        row["passed"]=False
    elif error=="reverse":
        row["reversed"]=True
    elif error=="counts":
        data["tests"][0]["identity_pass"]=2
    elif error=="year":
        data["year"]=2022
    elif error=="type":
        row["n_post"]=False
    elif error=="duplicate":
        data["rows"].append(dict(row))
    elif error=="test":
        data["tests"].pop()
    elif error=="variant":
        row["variant"]="<script>"
    with pytest.raises(ValueError):
        build_page(data)


def test_input_never_overwritten_and_writes_sibling(tmp_path,monkeypatch):
    path=tmp_path/"file.json"
    path.write_text(json.dumps(sample(),ensure_ascii=False),encoding="utf-8-sig")
    original=path.read_bytes()
    monkeypatch.setattr(sys,"argv",["p2_report.py","--input",str(path)])
    main()
    assert path.read_bytes()==original
    target=tmp_path/"report.html"
    assert target.read_text(encoding="utf-8")==build_page(sample())
    with pytest.raises(ValueError):
        render(target)


@pytest.mark.skipif(not shutil.which("node"), reason="Node not installed")
def test_all_filters_with_node_mock_dom():
    script=build_page(sample()).split("<script>")[1].split("</script>")[0]
    before="""
const assert=require('node:assert/strict');
const elts={};
for(const name of ['variant','subset','group','word','passed','visible','reset','empty']){
 elts[name]={value:'',checked:false,addEventListener(k,fn){this[k]=fn}};
}
elts.variant.value='main'; elts.subset.value='analysis'; elts.group.value='concepts';
const cards=[],articles=[];
for(const variant of ['main','stable']){
 for(const subset of ['analysis','core'])cards.push({dataset:{variant,subset}});
 for(const [group,core,passed,term] of [['status','1','1','가'],['identity','0','0','나'],
      ['identity_security','1','0','다'],['control','0','1','라'],['random','0','1','마']])
    articles.push({dataset:{variant,group,core,passed},querySelector:()=>({textContent:term})});
}
const document={getElementById:name=>elts[name],querySelectorAll:k=>k==='#rows .word'?articles:cards};
"""
    after="""
const shown=()=>articles.filter(q=>!q.hidden).length;
assert.equal(shown(),3);
elts.variant.value='stable';elts.variant.change();
elts.subset.value='core';elts.subset.change();
assert.equal(shown(),2);assert.equal(cards.filter(c=>!c.hidden).length,1);
assert.equal(cards[3].hidden,false);
elts.passed.checked=true;elts.passed.change();assert.equal(shown(),1);
elts.group.value='identity_security';elts.group.change();assert.equal(shown(),0);
assert.equal(elts.empty.hidden,false);
elts.group.value='random';elts.group.change();assert.equal(shown(),1);
elts.word.value='라';elts.word.input();assert.equal(shown(),0);
elts.group.value='control';elts.group.change();assert.equal(shown(),1);
elts.reset.onclick();assert.equal(shown(),3);assert.equal(cards[0].hidden,false);
"""
    result=subprocess.run(["node"],input=before+script+after,encoding="utf-8",capture_output=True)
    assert result.returncode==0,result.stderr
