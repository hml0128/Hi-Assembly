"""Offline HTML report. Use structured synthetic inputs only."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare.injection_report import LABELS, LEVELS, build_page, render


def example():
    def estimates(score):
        return dict(auc=score, paired_win=score/2,
                    auc_ci95=[score-.01, score+.01], paired_win_ci95=[score/2-.01, score/2+.01])

    def controls(score):
        return {c: {k: estimates(score + i/10) for k in LABELS} for i, c in enumerate(("C1", "C2", "C3"))}

    by_tier = {t: {p: dict(n_items=10, controls=controls(.11+.1*i+.01*j))
                   for j, p in enumerate(LEVELS)} for i, t in enumerate(("near", "random"))}
    contrasts = {c: {"tuned_prt_minus_tr": estimates(.03),
                     "tuned_prt_minus_base_prt": estimates(-.06)}
                 for c in ("C1", "C2", "C3")}
    primary = dict(n_items=30, valid_draws=1000, p_values=[.05, .1, .2],
                   controls=controls(.55), contrasts=contrasts)
    s = dict(models=list(LABELS), test_seeds=[1, 2], n_targets=8, by_tier=by_tier,
             primary=primary, bootstrap={"draws": 1000}, development={"hide": "UNUSED_DATA"})
    sampling = dict(by_seed={"0": 3, "1": 5, "2": 5}, n_contexts=100, unique_test_targets=8,
                    per_camp=20, attempted=30, rejected=2)
    corpus = dict(sentences_democratic=2000, sentences_conservative=3000)
    lm = dict(n=100, cropped=5, device="cpu", elapsed_seconds=1.3)
    return s, sampling, corpus, lm


def test_static_captions_and_embedded_results():
    html = build_page(*example())
    assert '2022년 정권 교체 전후' in html and '5,000개' in html
    assert '5% · 10% · 20%' in html and "2건 (6.7%)" in html
    assert 'UNUSED_DATA' not in html
    data = json.loads(re.search(r'id="data" type="application/json">(.*?)</script>', html)[1])
    assert list(data["labels"]) == list(LABELS)
    assert list(data["byTier"]["random"]) == list(LEVELS)
    assert data["primary"]["contrasts"]["C2"]["tuned_prt_minus_tr"]["auc"] == .03


def test_render_uses_given_folder(tmp_path):
    for name, item in zip(("summary", "sampling", "corpus", "lm"), example()):
        (tmp_path / f"{name}.json").write_text(json.dumps(item), encoding="utf-8")
    path = render(tmp_path, full=True)
    assert path == tmp_path / "report.html"
    page = path.read_text(encoding="utf-8")
    assert "전체 회의록에서 추출한 21대 표본" in page
    assert "2022년 정권 교체 전후" not in page


def test_json_cannot_break_the_script_boundary():
    s, sampling, corpus, lm = example()
    attack = "</script><img src=x onerror=alert(1)>"
    s["primary"]["extra"] = lm["device"] = attack
    page = build_page(s, sampling, corpus, lm)
    assert page.count("</script>") == 2
    assert "<img" not in page.lower() and "innerHTML" not in page
    assert "default-src 'none'" in page and "fetch(" not in page
    assert json.loads(re.search(r'id="data" type="application/json">(.*?)</script>', page)[1])[
        "primary"]["extra"] == attack


@pytest.mark.parametrize("error", ["empty", "target", "contexts", "seed", "cell", "model", "bad_number"])
def test_prevent_partial_or_stale_report(error):
    s, sampling, corpus, lm = example()
    if error == "empty":
        s["primary"] = None
    elif error == "target":
        s["n_targets"] += 1
    elif error == "contexts":
        lm["n"] += 1
    elif error == "seed":
        s["test_seeds"].append(0)
    elif error == "cell":
        del s["by_tier"]["near"]["0.05"]
    elif error == "model":
        del s["primary"]["controls"]["C1"]["tr"]
    else:
        s["primary"]["controls"]["C1"]["tr"]["auc"] = float("nan")
    with pytest.raises(ValueError):
        build_page(s, sampling, corpus, lm)


@pytest.mark.skipif(not shutil.which("node"), reason="Node not installed")
def test_synthetic_graph_and_controls():
    html = build_page(*example())
    payload = re.search(r'id="data" type="application/json">(.*?)</script>', html)[1]
    script = html.split("<script>")[1].split("</script>")[0]
    before = """
const assert=require('node:assert/strict');
class Element {
 constructor(tag){this.tag=tag;this.children=[];this.style={};this.attrs={};this.dataset={};}
 setAttribute(k,v){this.attrs[k]=v}
 appendChild(item){item.parentNode=this;this.children.push(item);return item}
 replaceChildren(){this.children=[]}
 querySelector(k){return new Element(k)}
 getBoundingClientRect(){return {width:360}}
 get childElementCount(){return this.children.length}
}
const elements={},buttons=['C1','C2','C3'].map(c=>Object.assign(new Element('button'),{dataset:{control:c}}));
const document={createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t),
  getElementById:id=>elements[id]??=new Element(id),querySelectorAll:()=>buttons};
const window={addEventListener(){}};
document.getElementById('metric').value='auc';document.getElementById('tier').value='near';
document.getElementById('data').textContent=""" + json.dumps(payload) + ";\n"
    after = """
function rows(id){return elements[id].children[0].children[1].children}
function curvesCount(){return elements.chart.children.filter(n=>n.tag==='polyline').length}
assert.equal(curvesCount(),3);
assert.equal(rows('primary').length,7);
assert.equal(rows('primary')[0].children[1].textContent,'0.550');
assert.equal(rows('trend')[0].children[1].textContent,'0.110');
buttons[2].onclick();
assert.equal(rows('primary')[0].children[1].textContent,'0.750');
elements.metric.value='paired_win';elements.metric.onchange();
assert.equal(rows('primary')[0].children[1].textContent,'0.375');
elements.tier.value='random';elements.tier.onchange();
assert.equal(rows('trend')[0].children[1].textContent,'0.205');
assert.equal(rows('trend')[0].children.length,6);
assert.equal(elements.contrasts.children.length,2);
elements.legend.children.at(-1).onclick();assert.equal(curvesCount(),7);
for(const input of toggles.values())input.checked=false;
toggles.get('tr').onchange();assert.equal(curvesCount(),0);
"""
    proc = subprocess.run(["node"], input=before+script+after, encoding="utf-8", capture_output=True)
    assert proc.returncode == 0, proc.stderr
