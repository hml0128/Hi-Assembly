"""No real speeches, model fits or external requests."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p3_compare.transfer_report import MATCH, PARTS, SCOPES, YEARS, build_page, render


def example():
    def score(v, count):
        return dict(auc=v, ci95=[v-.1, v+.1], speeches=count, speakers=25,
                    meetings_both_camps=3, within_meeting_auc=.567)

    def models(i):
        raw = {"pre_unseen": score(.65+i/100, 42), "post_unseen": score(.48, 45),
               "post_returning": {"auc": "DO_NOT_USE"}}
        target = {part: score(.512, 40) for part in PARTS}
        control = {part: score(.461, 40) for part in PARTS}
        contrast = {part: dict(auc_delta=.051, ci95=[-.017, .100]) for part in PARTS}
        return dict(models=dict(logit=raw, matched_target=target, matched_control=control),
                    contrasts={MATCH: contrast}, speeches=87, meetings=20, mentions=93)

    def pairs(a, b, c, d):
        items = zip([(int(y), p) for y in YEARS for p in ("pre", "post")], [a, b, c, d])
        return dict(total=dict(pairs=a+b+c+d, speeches=31, both_camps=2),
                    by_cell=[dict(year=y, period=p, pairs=n) for (y, p), n in items])

    transfer = dict(years={}, bootstrap=1000, contexts_sha256="test", pilot_meetings=15,
                    excluded_control_terms=["공정", "책임", "예산"])
    repeat = dict(years={}, bootstrap=1000, contexts_sha256="test")
    bills = dict(audit={"source_speeches": 174}, unavailable_meetings=1,
                 all=pairs(0, 3, 2, 0), new=pairs(0, 1, 1, 0))
    for i, y in enumerate(YEARS):
        transfer["years"][y] = {k: models(2*i+j) for j, k in enumerate(SCOPES)}
        repeat["years"][y] = {k: dict(pre=.73, post=.513, post_minus_pre=-.217,
                                     ci95=[-.41, -.07], speakers=22) for k in SCOPES}
    return transfer, repeat, bills


def test_aggregate_and_repeat_have_different_estimands():
    page = build_page(*example())
    all_members, repeat = page.split('<article id="all"')[1].split('<article id="repeat"')
    repeat = repeat.split("</article>")[0]
    assert "DO_NOT_USE" not in page
    assert all_members.count('class="track"') == repeat.count('class="track"') == 4
    assert '0.650</b><small>[0.550, 0.750]' in all_members
    assert '0.680</b><small>[0.580, 0.780]' in all_members
    assert '0.730' in repeat and '0.513' in repeat
    assert '−0.217</b><small>[−0.410, −0.070]' in repeat
    assert '−0.410' not in all_members and '0.650' not in repeat
    assert all_members.count('stroke-linecap="round"') == 8
    assert 'stroke-linecap="round"' not in repeat
    assert repeat.count('<circle') == repeat.count('<path') == 4
    assert '0.500은 무작위 수준' in page


def test_matched_and_within_meeting_are_separate():
    page = build_page(*example())
    first, second = page.split('<section id="matched">')[1].split("<details>")
    assert "+0.051</b><small>[−0.017, +0.100]" in first
    assert "0.512" in first and "0.461" in first and "40쌍" in first
    assert "0.567" not in first and "0.567" in second
    assert '2개 회의·법안 조합에서 5쌍' in second
    assert '다시 짝지으면 <strong>2쌍' in second
    assert 'data-sample' not in page.split('<section id="bills">')[1].split('</section>')[0]


def test_render_only_needs_three_summaries(tmp_path):
    for name, payload in zip(("transfer", "repeat_speakers", "bill_pairs"), example()):
        (tmp_path/f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    path = render(tmp_path)
    assert path == tmp_path/"report.html"
    page = path.read_text(encoding="utf-8")
    assert "발언 174건" in page and "공정·책임·예산" in page
    assert 'src=' not in page and 'fetch(' not in page
    assert 'default-src \'none\'' in page


@pytest.mark.parametrize("failure", ["hash", "n", "paired", "matched", "bills", "auc", "ci"])
def test_reject_incompatible_results(failure):
    data, repeat, bills = example()
    first = data["years"]["2017"]["all"]
    if failure == "hash":
        repeat["contexts_sha256"] = "other"
    elif failure == "n":
        bills["audit"]["source_speeches"] += 1
    elif failure == "paired":
        repeat["years"]["2017"]["all"]["post_minus_pre"] = .6
    elif failure == "matched":
        first["models"]["matched_target"]["post_unseen"]["speakers"] += 1
    elif failure == "bills":
        bills["new"]["total"]["pairs"] = 42
    elif failure == "auc":
        first["models"]["logit"]["pre_unseen"]["auc"] = float("nan")
    else:
        first["models"]["logit"]["pre_unseen"]["ci95"] = [.73, .46]
    with pytest.raises(ValueError):
        build_page(data, repeat, bills)


def test_escape_terms_and_do_not_serialize_unused_inputs():
    data, repeat, bills = example()
    data["excluded_control_terms"].append("</p><script>attack()</script>")
    repeat["confidential"] = "never publish"
    page = build_page(data, repeat, bills)
    assert page.count("<script>") == 1 and "never publish" not in page
    assert "&lt;script&gt;" in page


@pytest.mark.skipif(not shutil.which("node"), reason="Node not installed")
def test_independent_scope_and_panel_filters():
    script = build_page(*example()).split("<script>")[1].split("</script>")[0]
    before = """
const assert=require('node:assert/strict');
function nodes(key,values){
 return values.map(v=>({dataset:{[key]:v},setAttribute(k,v){this[k]=v}}));
}
const scopes=nodes('scope',['both','all','outside_pilot']);
const panels=nodes('panel',['both','all','repeat']);
const groups=nodes('group',['all','repeat']);
const samples=nodes('sample',['all','outside_pilot','all','outside_pilot']);
const document={querySelectorAll:key=>({'[data-scope]':scopes,'[data-panel]':panels,
   '[data-group]':groups,'[data-sample]':samples})[key]};
"""
    after = """
scopes[2].onclick();panels[2].onclick();
assert.deepEqual(samples.map(n=>n.hidden),[true,false,true,false]);
assert.deepEqual(groups.map(n=>n.hidden),[true,false]);
assert.equal(scopes[2]['aria-pressed'],'true');
scopes[0].onclick();
assert.equal(samples.some(n=>n.hidden),false);
assert.equal(groups[0].hidden,true);
panels[0].onclick();
assert.equal(groups.some(n=>n.hidden),false);
"""
    proc = subprocess.run(["node"], input=before+script+after, encoding="utf-8", capture_output=True)
    assert proc.returncode == 0, proc.stderr
