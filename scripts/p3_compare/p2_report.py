"""Render one P2 cross-turnover classification summary as an offline Korean report."""

from __future__ import annotations

import argparse
from html import escape
import json
from math import isfinite
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2] / "results/p2_f1/summary.json"
VARIANTS = {"main": "기본 분석", "wide": "S1 · 진영 확대", "stable": "S2 · 당적 변경 의원 제외",
            "no_acting": "S3 · 권한대행 기간 제외"}
SUBSETS = {"analysis": "전체 분석 대상", "core": "핵심 대상"}
GROUPS = {"status": "지위어", "identity": "정체성어 · 비안보", "identity_security": "정체성어 · 안보",
          "control": "지정 대조어", "random": "무작위 대조어"}
CONCEPTS = {"status", "identity", "identity_security"}
AUX = {"post_majority_accuracy": "다수 진영", "post_committee_accuracy": "위원회만",
       "post_unseen_accuracy": "의원 분리", "post_balanced_accuracy": "균형 정확도", "post_auc": "AUC"}


def count(n):
    if type(n) is not int or n < 0:
        raise ValueError("Expected a nonnegative integer")
    return f"{n:,}"


def number(x, *, threshold=None, p=False):
    if x is None:
        return "—"
    if type(x) not in (float, int) or not isfinite(x) or not 0 <= x <= 1:
        raise ValueError("Expected a probability")
    if p and x < .001:
        return "&lt;0.001"
    # Do not round a word on to the opposite side of the decision rule.
    label = f"{x:.3f}"
    if threshold is not None and x < threshold <= float(label):
        return "&lt;" + label
    return label


def _chart(pre, post, baseline):
    """Markers keep their size under resizing. The axis is shared across rows."""
    parts = ['<svg class="track" width="100%" height="34" aria-hidden="true">']
    for x in (0, 25, 50, 75, 100):
        parts.append(f'<line x1="{x}%" x2="{x}%" y2="34" class="{"half" if x == 50 else "guide"}"/>')
    if pre is not None and post is not None:
        parts.append(f'<line x1="{100*pre}%" x2="{100*post}%" y1="10" y2="24" class="join"/>')
    if baseline is not None and post is not None:
        parts.append(f'<line x1="{100*baseline}%" x2="{100*baseline}%" y1="14" y2="34" '
                     'stroke="#38595b" stroke-width="2.5"/>')
    for x, y, color, mark in ((pre, 10, "#006152", '<circle r="5.5"/>'),
                              (post, 24, "#b74a1d", '<path d="M0 -7 L7 0 0 7 -7 0 Z"/>')):
        if x is not None:
            parts.append(f'<svg x="{100*x}%" y="{y}" width="1" height="1" overflow="visible" '
                         f'fill="{color}" stroke="#fff" stroke-width="1.2">{mark}</svg>')
    parts.append('<g class="mobile" font-size="11" fill="#486660"><text y="48">0</text>'
                 '<text x="50%" y="48" text-anchor="middle">0.5</text>'
                 '<text x="100%" y="48" text-anchor="end">1</text></g></svg>')
    return "".join(parts)


def _word(r):
    variant, group = r["variant"], r["group"]
    if (variant not in VARIANTS or group not in GROUPS or type(r["core"]) is not bool
            or type(r["passed"]) is not bool or not isinstance(r["term"], str) or not r["term"].strip()):
        raise ValueError("Unknown word, group or variant")
    pre, post = r["pre_accuracy"], r["post_accuracy"]
    p1, p2 = number(pre, threshold=.55), number(post, threshold=.5)
    if ((r["passed"] and (pre is None or pre < .55))
            or (not r["passed"] and post is not None)
            or (post is not None and r["reversed"] is not (post < .5))
            or (post is None and r["reversed"] is True)):
        raise ValueError("Inconsistent eligibility or post accuracy")
    label, flag = ("0.5 미만", "below") if r["reversed"] else ("0.5 이상", "above")
    if post is None:
        label, flag = ("기준 미달" if pre is not None and pre < .55 else "평가 불가"), "skip"
    name = escape(r["term"])
    details = "".join(f'<div><dt>{title}</dt><dd>{number(r.get(key))}</dd></div>'
                      for key, title in AUX.items())
    fold = (f'<details><summary>{name} 교체 후 보조 지표</summary><dl>{details}</dl></details>'
            if post is not None else "")
    show = variant == "main" and group in CONCEPTS
    return f"""<article class="word" data-variant="{variant}" data-group="{group}"
    data-core="{int(r["core"])}" data-passed="{int(r["passed"])}"{"" if show else " hidden"}>
      <div class="grid"><div><b class="term">{name}</b><small>{GROUPS[group]}</small></div>
       <div class="vol"><span class="mobile">용례 수</span><span>{count(r["n_pre"])} → {count(r["n_post"])}</span></div>
       {_chart(pre,post,r.get("post_majority_accuracy"))}
       <div class="pre"><span class="mobile">● 교체 전</span>{p1}</div>
       <div class="post"><span class="mobile">◆ 교체 후</span>{p2}</div>
       <div class="flag {flag}">{label}</div></div>{fold}
    </article>"""


def _share(test, group, title, n):
    below, passed = test[group+"_below"], test[group+"_pass"]
    num, den = count(below), count(passed)
    if not 0 <= below <= passed <= n:
        raise ValueError("Inconsistent test denominator")
    proportion = below / passed if passed else 0
    share = f"{proportion:.1%}" if passed else "산출 불가"
    return f"""<div class="share"><h3>{title}</h3>
      <div><b>{num} / {den}</b><span>{share}</span></div>
      <div class="meter" aria-hidden="true"><div style="width:{100*proportion:.3f}%"></div></div>
      <small>후보 {count(n)}개 중 {den}개로 계산</small></div>"""


def _card(test, rows):
    subset, variant = test["subset"], test["variant"]
    eligible = [r for r in rows if r["variant"] == variant and r["group"] in CONCEPTS
                and (subset == "analysis" or r["core"])]
    status = sum(r["group"] == "status" for r in eligible)
    identity = len(eligible) - status
    for group in ("status","identity"):
        kept = [r for r in eligible if (r["group"] == "status") == (group == "status")
                and r["passed"] and r["post_accuracy"] is not None]
        if (test[group+"_pass"] != len(kept) or
                test[group+"_below"] != sum(r["reversed"] for r in kept)):
            raise ValueError("Test counts disagree with eligible words")
    p = number(test["p"], p=True)
    visible = variant == "main" and subset == "analysis"
    caption = (f'양측 검정 p값 {p}' if test["p"] is not None else '검정값 산출 불가')
    return f"""<div class="test" data-variant="{variant}" data-subset="{subset}"{"" if visible else " hidden"}>
      <p class="scope">{VARIANTS[variant]}　/　{SUBSETS[subset]} {count(len(eligible))}개</p>
      <div class="cards">{_share(test,"status","지위어",status)}
       {_share(test,"identity","정체성어",identity)}
       <div class="fisher"><h3>피셔의 정확 검정</h3><b>{caption}</b>
        <small>두 단어군의 0.5 미만 비율 비교</small></div></div></div>"""


def _options(labels):
    return "".join(f'<option value="{key}">{title}</option>' for key,title in labels.items())


def build_page(data):
    year, flip = data["year"], data["flip"]
    if type(year) is not int or {"F1":2017,"F2":2022}.get(flip) != year:
        raise ValueError("Unknown election")
    rows, tests = data["rows"], data["tests"]
    if not rows or len({(r["variant"],r["term"]) for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate word rows")
    variants = {r["variant"] for r in rows}
    subsets = {t["subset"] for t in tests}
    cells = {(t["variant"],t["subset"]) for t in tests}
    if (not variants <= VARIANTS.keys() or not subsets <= SUBSETS.keys()
            or ("main","analysis") not in cells or len(cells)!=len(tests)
            or cells!={(v,s) for v in variants for s in subsets}):
        raise ValueError("Missing or duplicate Fisher tests")
    words = "".join(_word(r) for r in rows)
    cards = "".join(_card(t,rows) for t in tests)
    variants_html = _options({k:v for k,v in VARIANTS.items() if k in variants})
    subsets_html = _options({k:v for k,v in SUBSETS.items() if k in subsets})
    groups_html = _options({"concepts":"모든 개념어",**GROUPS})
    label = "F1 · 2017년 탐색 분석" if flip=="F1" else "F2 · 2022년 비교 분석"
    date_note = ("2017년 교체 전은 20대 국회가 시작된 2016년 5월 30일부터입니다. "
                 "이 표에는 2022년 교체에 대한 시험 결과가 없습니다." if flip=="F1" else "")
    return _HEAD + f"""
    <div class="mast"><b>HI-ASSEMBLY</b><span>국회 회의록 연구　/　P2 비교</span></div>
    <header><div class="tag">{label}</div>
      <h1>정권이 바뀌어도 진영을 구분할 수 있을까?</h1>
      <p>각 단어가 쓰인 문맥으로 어느 진영의 발언인지 예측했습니다. 교체 전에 배운 규칙을 교체 후에 적용해, 여야 지위와 관련된 단어와 정당 정체성에 가까운 단어의 결과를 비교합니다.</p>
    </header>
    <section id="contrast">
      <div class="tag">01　단어군 비교</div>
      <h2>교체 후 정확도가 0.5 미만인 단어는 얼마나 될까?</h2>
      <p>교체 전 의원을 다섯 묶음으로 나눠 예측하고 <strong>정확도가 0.55 이상</strong>인 단어를 골랐습니다.
      아래 숫자는 <strong>교체 후 정확도가 0.5 미만인 단어 수 / 비교에 포함된 단어 수</strong>입니다. 교체 후 정확도를 계산할 수 없는 단어는 분모에서 뺐습니다. 정체성어에는 안보 관련 단어도 포함합니다.</p>
      <div class="tools"><label>진영과 기간<select id="variant">{variants_html}</select></label>
        <label>단어 범위<select id="subset">{subsets_html}</select></label></div>
      <div id="comparison" aria-live="polite">{cards}</div>
      <aside>0.5는 두 진영 중 하나를 같은 확률로 무작위 선택할 때의 기대 정확도입니다. 진영별 용례 수가 다르면 다수 진영만 선택해도 이보다 높을 수 있습니다. 0.5 미만이라는 사실만으로 단어의 뜻이 반대로 바뀌었다고 결론 내릴 수 없습니다.</aside>
    </section>
    <section id="words">
      <div class="tag">02　단어별 결과</div>
      <h2>단어마다 정확도가 어떻게 달라졌을까?</h2>
      <p>초록 원은 교체 전, 주황 마름모는 교체 후의 정확도입니다. 가운데 점선은 0.5입니다.
      짧은 세로 막대는 교체 전 다수 진영만 예측했을 때의 교체 후 정확도입니다.
      대조어는 위의 단어군 비교에서 제외하며 핵심 대상 선택과 관계없이 따로 봅니다.</p>
      <div class="tools">
        <label>분류<select id="group">{groups_html}</select></label>
        <label>단어 검색<input type="search" id="word" autocomplete="off" placeholder="단어 입력"></label>
        <label class="check"><input type="checkbox" id="passed">교체 전 기준 통과만</label>
        <button id="reset" type="button">선택 초기화</button>
      </div>
      <div class="note" id="visible" aria-live="polite"></div>
      <div class="grid axis" aria-hidden="true"><span>단어</span><span>용례 수 (전 → 후)</span>
       <span class="ticks"><span>0</span><span>0.25</span><span>0.5</span><span>0.75</span><span>1</span></span>
       <span class="pre">● 교체 전</span><span class="post">◆ 교체 후</span><span>교체 후 판정</span></div>
      <div id="rows">{words}</div>
      <p id="empty" hidden>조건에 맞는 단어가 없습니다. 다른 분류를 선택하거나 검색어를 지워 보세요.</p>
      <p class="note">기준을 통과한 단어 아래에서 보조 지표를 펼칠 수 있습니다. 계산할 수 없는 값은 — 로 표시합니다. 통과 여부와 판정에는 반올림 전 값을 사용합니다.</p>
    </section>
    <section id="method"><h2>분석 방법과 해석 범위</h2>
      <ul>
       <li>{year}년 5월 10일을 기준으로 교체 전후 각 12개월 안의 발언을 비교했습니다. {date_note}</li>
       <li>지위어는 여야 역할에 따라 쓰임이 달라질 것으로 예상한 단어입니다. 정체성어는 정당의 관점이 유지될 것으로 예상한 단어입니다. 이 분류는 분석 전에 정했습니다.</li>
       <li>전체 분석 대상은 두 교체의 시기와 진영별로 화자 20명 및 용례 50건 이상인 단어입니다. 핵심 대상은 각 칸에서 화자 30명 및 용례 100건 이상인 단어입니다.</li>
       <li>같은 문장에서 대상 단어 앞뒤 최대 10개씩의 토큰 빈도와 위원회 정보를 이용해 로지스틱 회귀를 학습했습니다. 교체 전 정확도는 한 의원의 발언이 훈련과 평가에 겹치지 않게 한 5겹 교차검증 결과입니다. 교체 후에는 교체 전 전체로 재학습한 모델을 적용했습니다. 용례마다 한 표로 셉니다.</li>
       <li>보조 지표에서 ‘다수 진영’은 교체 전 다수 진영을 계속 예측한 값입니다. ‘위원회만’은 단어 없이 위원회 정보만 썼을 때의 정확도입니다. ‘의원 분리’는 평가 의원의 교체 전 발언을 훈련에서 뺀 교체 후 정확도입니다.</li>
       <li>균형 정확도는 각 진영에서 맞힌 비율의 평균입니다. AUC는 두 진영에서 한 용례씩 뽑았을 때 모델이 순서를 맞히는 비율이며 동점은 절반으로 셉니다.</li>
       <li>같은 회의와 의원의 발언이 여러 단어에 쓰일 수 있습니다. 단어별 결과의 독립성이 제한되므로 피셔 검정의 p값은 조심해서 해석해야 합니다. 의제나 어휘 변화도 정확도에 영향을 줄 수 있습니다.</li>
      </ul>
    </section>
    <footer>Hi-Assembly　/　{label}　·　교체 전후 진영 분류</footer></main>""" + _SCRIPT


def render(source):
    source = Path(source)
    result = source.with_name("report.html")
    if source.resolve() == result.resolve():
        raise ValueError("Input and output paths must differ")
    page = build_page(json.loads(source.read_text(encoding="utf-8-sig")))
    result.write_text(page,encoding="utf-8")
    return result


_HEAD = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>정권 교체 전후 진영 분류 · 국회 회의록</title>
<style>
*{box-sizing:border-box}[hidden],.mobile{display:none!important}
body{margin:0;background:#f6f6ef;color:#142e2c;font:16px/1.6 'Malgun Gothic','Apple SD Gothic Neo',sans-serif;word-break:keep-all;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:auto;padding:20px 24px 50px}
.mast,.tag,.note,footer{font-size:13px}
.mast{display:flex;justify-content:space-between;color:#36544d;margin:0 3px 14px}
.mast b,.tag{letter-spacing:.09em}
header{background:#073f3b;color:white;border-radius:15px;padding:26px 32px;border-left:6px solid #d69849}
.tag{font-weight:bold;color:#006958}header .tag{color:#f0d6a0}
header p{font-size:17px;color:#e1efea;max-width:860px}
h1,h2,h3{line-height:1.42;letter-spacing:-.04em;margin:6px 0 8px}
h1{font-size:clamp(25px,3.5vw,38px)}h2{font-size:clamp(20px,3vw,26px)}
h3{font-size:17px;margin:0 0 4px}
p{margin:7px 0}section{margin-top:18px;border:1px solid #d8dfd8;background:#fffefa;padding:24px 28px;border-radius:14px}
section p,li{font-size:15px;color:#36534d}section strong{color:#103c34}
.tools{display:flex;gap:14px 22px;flex-wrap:wrap;align-items:end;margin:17px 0}
label{font-size:13px;color:#3f5d55;font-weight:bold;max-width:100%}
select,input,button{font:inherit;font-weight:normal;font-size:14px;color:#173c36}
select,input[type=search],button{display:block;min-height:39px;max-width:100%;background:white;border:1px solid #a9beb7;border-radius:7px;margin-top:3px;padding:5px 10px}
button,select,.check,summary{cursor:pointer}button:hover,select:hover{border-color:#07584e}
button{color:#07584e;font-weight:bold;margin-left:auto}
.check{display:flex;align-items:center;min-height:39px;gap:4px;font-size:14px}
input[type=checkbox]{height:17px;width:17px;accent-color:#006152}
:focus-visible{outline:3px solid #d6912b;outline-offset:3px}
.scope,.note{color:#516b65}.scope{font-size:14px;margin-bottom:7px}#visible{margin:12px 0 7px}
.cards{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px}
.cards>div{padding:17px 19px;background:#eef5ee;border-radius:10px;color:#07493e}
.cards .fisher{background:#f0f1eb;color:#30473e}
.cards b{font-weight:bold;font-size:clamp(20px,2.6vw,28px);line-height:1.4}
.fisher b{font-size:clamp(17px,2.1vw,22px);display:block;margin:14px 0 10px}
.share>div:first-of-type{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:2px 10px}
.share span{font-size:17px}.meter{height:7px;border-radius:8px;background:#d4e3dd;margin:8px 0}
.meter>div{background:#167059;height:100%;border-radius:inherit}
small{font-size:13px;color:#4f6961;display:block}
aside{margin-top:15px;border-left:3px solid #bc8940;border-radius:8px;background:#f6f1e3;color:#554229;padding:12px 16px;font-size:14px}
.grid{display:grid;grid-template-columns:141px 156px minmax(110px,1fr) repeat(3,95px);align-items:center;gap:14px;padding:9px 12px}
.grid>*:not(:first-child){text-align:center}
.axis{font-size:13px;background:#e9f1eb;color:#36554e;font-weight:bold}
.ticks{display:flex;justify-content:space-between;font-size:12px;font-weight:400}
.term{font-size:17px}.vol{font-size:13px;color:#37534c}
.track{display:block;overflow:visible}
.join{stroke:#8da79f;stroke-width:2}.guide{stroke:#e1ebe6}.half{stroke:#637f76;stroke-dasharray:3 3}
.pre,.post{font-weight:bold}.pre{color:#006152}.post{color:#aa4217}.word .pre,.word .post{font-size:17px}
.flag{font-size:13px;padding:4px 5px;border-radius:6px}
.below{color:#8b391a;background:#ffecd9;font-weight:bold}.above{color:#14554a;background:#e9f4ed}.skip{color:#59655f;background:#eeefec}
.word{border-bottom:1px solid #dbe4df}.word:hover,.word:focus-within{background:#f7faf6}
details{margin:-3px 10px 8px 12px;font-size:13px}summary{color:#176154;width:fit-content}
dl{display:grid;grid-template-columns:repeat(5,1fr);background:#ecf2ee;padding:12px;margin:7px 0;border-radius:8px;gap:10px}
dt{color:#426159}dd{margin:0;font-weight:bold;font-size:15px}
#empty{padding:20px;text-align:center;background:#f6f4ec}
ul{padding-left:20px;margin:10px 0 0}li+li{margin-top:5px}footer{color:#506961;margin-top:16px}
@media(max-width:930px){
 main{padding:15px 14px 35px}section{padding:20px 17px}
 .grid{grid-template-columns:124px 132px minmax(100px,1fr) repeat(3,78px);gap:8px}
 .cards>div{padding:14px 12px}
}
@media(max-width:760px){
 .cards{grid-template-columns:1fr 1fr}.cards .fisher{grid-column:1/-1}.fisher b{margin:0}
 .fisher h3,.fisher b{display:inline-block;margin-right:14px}
 .axis{display:none}.mobile{display:block!important;font-size:12px}
 .grid{grid-template-columns:repeat(3,minmax(0,1fr));padding:11px 4px;gap:7px 4px}
 .grid>div:first-child{grid-column:span 2}.vol{text-align:right!important}
 .track{grid-column:1/-1;height:51px;width:97%;margin:auto}
 .flag{justify-self:center;min-width:80px}
 .word{border-top:1px solid #dbe4df;border-bottom:0}
 .word details{margin:0 4px 12px}dl{grid-template-columns:repeat(3,1fr)}
}
@media(max-width:520px){
 main{padding:12px 9px 25px}header,section{padding:17px 13px}
 header p{font-size:16px}section p,li{font-size:14px}.mast,.tag,footer,.note,small{font-size:12px}
 .tools{gap:9px}.tools label:not(.check){width:100%}input[type=search],select{width:100%}
 h3,.share span{font-size:15px}.cards>div{padding:12px 10px}.cards b{font-size:19px}
 .share>div:first-of-type{display:grid;grid-template-columns:1fr}.share b{white-space:nowrap}
 .fisher h3,.fisher b{display:block;margin-right:0}.fisher b{font-size:17px}
}
@media print{
 *{print-color-adjust:exact}body{background:white}main{padding:0}
 .word,.cards,header{break-inside:avoid}.tools,summary{display:none}
}
</style></head><body><main>"""


_SCRIPT = """<script>
'use strict';
const el=id=>document.getElementById(id);
const rows=[...document.querySelectorAll('#rows .word')];
const tests=document.querySelectorAll('#comparison .test');
function update(){
 const v=el('variant').value, s=el('subset').value, g=el('group').value;
 const query=el('word').value.trim();
 for(const card of tests)card.hidden=card.dataset.variant!==v||card.dataset.subset!==s;
 let n=0, pass=0;
 for(const row of rows){
  const d=row.dataset;
  const control=['control','random'].includes(d.group);
  row.hidden=d.variant!==v || (g==='concepts'?control:g!==d.group)
    || (s==='core'&&!control&&d.core!=='1') || (el('passed').checked&&d.passed!=='1')
    || !row.querySelector('.term').textContent.includes(query);
  if(!row.hidden){n++;if(d.passed==='1')pass++}
 }
 el('empty').hidden=n>0;
 el('visible').textContent='표시한 단어 '+n+'개　·　이 중 교체 전 기준 통과 '+pass+'개';
}
for(const id of ['variant','subset','group','passed'])el(id).addEventListener('change',update);
el('word').addEventListener('input',update);
el('reset').onclick=()=>{
 el('variant').value='main';el('subset').value='analysis';el('group').value='concepts';
 el('word').value='';el('passed').checked=false;
 update();
};
update();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(render(args.input))


if __name__ == "__main__":
    main()
