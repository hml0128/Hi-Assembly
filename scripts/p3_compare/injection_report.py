"""Render a portable, offline Korean report after injection_evaluate.py."""
from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path

LABELS = {
    "tr": "M2 · TR",
    "base_prt": "기본 KLUE · PRT",
    "tuned_prt": "추가 학습 KLUE · PRT",
    "ppmi": "PPMI",
    "base_apd": "기본 KLUE · APD",
    "tuned_apd": "추가 학습 KLUE · APD",
    "freq": "출현 빈도",
}
LEVELS = ("0.05", "0.10", "0.20", "0.35", "0.50")


def _validate(summary, sampling, lm):
    if not summary.get("primary") or not summary.get("models"):
        raise ValueError("No near-donor primary test estimates")
    if summary["n_targets"] != sampling["unique_test_targets"]:
        raise ValueError("Test target count differs between sampling and results")
    if sampling["n_contexts"] != lm["n"]:
        raise ValueError("LM and sampling context counts differ")
    if 0 in summary["test_seeds"]:
        raise ValueError("Development seed should not be present")
    n = sum(sampling["by_seed"][str(i)] for i in summary["test_seeds"])
    for tier in ("near", "random"):
        for p in LEVELS:
            cell = summary["by_tier"].get(tier, {}).get(p)
            if not cell or cell["n_items"] != n:
                raise ValueError(f"Incomplete {tier} panel at p={p}")
    for cell in [summary["primary"], *(v for d in summary["by_tier"].values() for v in d.values())]:
        for control in ("C1", "C2", "C3"):
            if set(cell["controls"].get(control, {})) != set(summary["models"]):
                raise ValueError(f"Incomplete model comparison for {control}")
    return n


def build_page(summary, sampling, corpus, lm, *, full=False):
    """Use aggregate values only. Report no speech text or word identities."""
    n = _validate(summary, sampling, lm)
    names = {k: LABELS.get(k, k) for k in [*LABELS, *summary["models"]] if k in summary["models"]}
    payload = {"labels": names, "levels": LEVELS, "primary": summary["primary"],
               "byTier": summary["by_tier"], "perCamp": sampling["per_camp"]}
    # Protect the raw-text script boundary, including hostile field names.
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    serialized = serialized.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    dem, con = corpus["sentences_democratic"], corpus["sentences_conservative"]
    cells = summary["primary"]
    collection = "전체 회의록에서 추출한 21대 표본" if full else "2022년 정권 교체 전후 회의 표본"
    seed_counts = " · ".join(f'{int(i)}번 {int(sampling["by_seed"][str(i)]):,}개'
                             for i in summary["test_seeds"])
    attempts = int(sampling.get("attempted", 0))
    rejects = int(sampling.get("rejected", 0))
    rejection = f"{rejects:,}건 ({rejects / attempts:.1%})" if attempts else "집계 없음"
    rates = " · ".join(f"{p:.0%}" for p in cells["p_values"])
    caption = f"""<header>
      <div class="eyebrow">HI-ASSEMBLY<span> / </span>21대 국회<span> / </span>{collection}</div>
      <h1>단어의 쓰임을 바꾸면 모델이 알아챌까?</h1>
      <p>실제 국회 발언에서 한쪽 진영의 문맥만 바꿨습니다. 모델이 이 변화를 단어의 빈도나 위원회 구성 변화와 구분하는지 살펴봅니다.</p>
      <div class="kpis">
       <div>표집한 문장<strong>{dem + con:,}개</strong></div>
       <div>서로 다른 시험 단어<strong>{summary["n_targets"]:,}개</strong></div>
       <div>조건별 시험 항목<strong>{n:,}건</strong></div>
       <div>단어당 진영별 원문<strong>{sampling["per_camp"]:,}개</strong></div>
      </div></header>"""
    footnote = f"""<section class="methods">
      <h2>이 결과를 읽을 때</h2>
      <p>이 실험은 인위적으로 바꾼 문맥을 검출하는 능력을 봅니다. 실제 정치적 의미 차이나 정권 교체의 효과를 입증할 수 없습니다. 손대지 않은 원문에도 이미 진영별 차이가 있을 수 있습니다.</p>
      <p>목표어 단위로 시험 자료를 {summary["bootstrap"]["draws"]:,}번 다시 뽑았습니다. 같은 단어의 모든 시드와 주입률, 모델을 함께 옮겼습니다. 유효한 {cells["valid_draws"]:,}번의 추출에서 2.5%와 97.5% 지점을 구했습니다. 단어를 공유하는 발언, 기증어 선택, 학습 자체의 불확실성은 별도로 반영하지 않았습니다.</p>
      <details><summary>자료 구성과 검증 내역</summary>
        <ul>
          <li>국회사무처 국회회의록시스템에서 가져온 발언을 썼습니다. 한 발언에서 최대 한 문장을 뽑고, 정당·여야와 의원명 단서를 가린 뒤 중복을 제외했습니다. 민주 계열 {dem:,}문장, 보수 계열 {con:,}문장입니다.</li>
          <li>시험 시드별 목표어 수는 {seed_counts}입니다. 0번은 개발용이라 제외했습니다. 한 단어가 여러 시드에 나오므로 항목 수가 고유 단어 수보다 많을 수 있습니다.</li>
          <li>민주 계열 문맥은 그대로 둡니다. 보수 계열에서 목표어가 든 문장 일부를 빼고, 그 수만큼 다른 명사인 기증어가 쓰인 문장을 가져와 기증어를 목표어로 바꿉니다. 목표어의 출현 수는 일정합니다.</li>
          <li>받침 부류와 독립 명사 여부를 확인하고 바꾼 문장을 다시 형태소 분석했습니다. 개발과 시험을 합친 교체 시도 {attempts:,}건 중 거부된 시도는 {rejection}입니다. 탈락한 기증어 후보의 시도도 포함됩니다.</li>
          <li>언어모델에 넣은 문맥은 중복을 정리한 {lm["n"]:,}개입니다. 그중 {lm["cropped"]:,}개는 길이 제한에 맞게 목표어를 중심으로 잘랐습니다. 실행 장치는 {escape(str(lm["device"]).upper())}이며 두 모델 처리에 총 {lm["elapsed_seconds"]:,.1f}초가 걸렸습니다.</li>
        </ul>
      </details>
      <details><summary>모델 이름과 점수 계산법</summary>
        <p>TR은 중심 단어에 진영 표시를 붙이고 공통 공간에서 각 진영의 벡터를 계산합니다. PPMI는 주변 단어의 동시 출현에 가중치를 준 벡터를 그대로 씁니다. 출현 빈도 모델은 양쪽 목표어 개수의 로그 비율에 절댓값을 취합니다.</p>
        <p>KLUE-RoBERTa 기본 모델과 별도 국회 회의에서 추가 학습한 모델을 고정해 같은 문맥을 읽혔습니다. PRT는 진영별 평균 벡터 사이의 코사인 거리입니다. APD는 서로 다른 진영의 문맥을 하나씩 짝지어 얻은 코사인 거리의 평균입니다.</p>
      </details>
    </section>"""
    return (_HEAD + caption + _BODY.replace("__RATES__", rates) + footnote
            + '<footer>Hi-Assembly　/　국회 회의록 합성 주입 실험</footer></main>'
            + '<script id="data" type="application/json">' + serialized + '</script>' + _JS)


def render(folder, *, full=False):
    folder = Path(folder)
    inputs = [json.loads((folder / f"{name}.json").read_text(encoding="utf-8-sig"))
              for name in ("summary", "sampling", "corpus", "lm")]
    page = build_page(*inputs, full=full)
    path = folder / "report.html"
    path.write_text(page, encoding="utf-8")
    return path


def main(argv=None):
    if __package__:
        from .injection_corpus import folders
    else:
        from injection_corpus import folders
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    _, out = folders(args.full)
    print(render(out, full=args.full))


_HEAD = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>단어의 쓰임을 바꾸면 모델이 알아챌까? · 국회 회의록 합성 주입 실험</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#142e36;font:16px/1.65 'Malgun Gothic',sans-serif;word-break:keep-all;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
main{max-width:1130px;margin:auto;padding:30px 24px 42px}
header{background:#0c3b3a;color:white;padding:30px 34px;border-radius:18px}
h1,h2,h3,p{margin:0}h1,h2{line-height:1.35;letter-spacing:-.045em}
h1{font-size:clamp(26px,4vw,39px);margin:12px 0 9px}
h2{font-size:clamp(19px,3.4vw,24px)}h3{font-size:16px}
.eyebrow,.over{font-size:13px;letter-spacing:.05em;font-weight:bold}
.eyebrow,header p{color:#d4eae7}.eyebrow span{color:#82bfb1;margin:0 6px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);margin-top:22px;padding-top:17px;border-top:1px solid #43827b;color:#c1deda;gap:10px;font-size:14px}
.kpis strong{display:block;color:#fff;font-size:clamp(20px,3vw,27px)}
button,select{font:inherit;font-size:14px;background:#fff;color:#20464d;border:1px solid #b6c8c9;border-radius:8px;padding:7px 12px;cursor:pointer}
button[aria-pressed=true]{color:#fff;background:#006953;border-color:#006953}
button:hover,select:hover{border-color:#006953}button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #db9127;outline-offset:2px}
nav,.line,.opts,.legend{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
nav,.line{justify-content:space-between}
nav{margin:8px 0 0;padding:14px 0 10px}nav strong{font-size:14px}
section{background:#fff;border:1px solid #d4e0df;border-radius:14px;padding:25px;margin-top:16px}
.over{color:#006953;display:block;margin-bottom:5px}
.note,.methods p,.methods li{font-size:14px;color:#415962;line-height:1.8}
.note{margin:7px 0}#explain{border-left:3px solid #07997d;padding:4px 12px;font-size:15px;color:#214b50}
.scroll{overflow:auto;margin:16px 0 10px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;text-align:right}th,td{padding:10px;border-bottom:1px solid #e5ebea}
th:first-child{text-align:left;background:white;position:sticky;left:0;z-index:1}thead th,thead th:first-child{color:#44626a;background:#eef4f3}
tbody th{font-weight:500}tr.emph th,tr.emph td{background:#edf8f4;font-weight:bold;color:#004b42}
.interval{background:#eff2f3;position:relative;height:12px;border-radius:4px}
.interval:before{content:"";position:absolute;left:50%;height:100%;width:1px;background:#799098}
.interval i,.interval b{position:absolute;background:currentColor;top:4px;height:4px;border-radius:3px}
.interval b{height:10px;width:10px;margin-left:-5px;top:1px;border-radius:50%;outline:2px solid #fff}
#primary td:nth-child(4){width:40%}.scale{display:flex;justify-content:space-between}
.delta{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:14px}
.delta div{border-left:3px solid #00846a;background:#f4f8f7;border-radius:5px;padding:14px 16px;color:#34545a;font-size:14px}
.delta strong{font-size:22px;color:#094f42;margin-right:10px}
.delta span{display:block}.legend{margin-top:13px;gap:6px 15px}
.legend label{display:flex;align-items:center;font-size:13px;cursor:pointer;gap:4px}
.legend button{font-size:12px;padding:4px 8px}.legend input{width:15px;height:15px}
.legend i{width:9px;height:9px;border-radius:50%;margin-right:3px;display:inline-block}
svg{width:100%;display:block;margin-top:13px;overflow:visible}
summary{cursor:pointer;color:#006953;font-weight:bold;font-size:15px}
details{margin-top:16px}.methods p,.methods li{margin-top:8px}ul{padding-left:22px}footer{margin-top:18px;color:#567179;font-size:12px}
@media(max-width:720px){main{padding:14px 12px}section,header{padding:17px 14px}.kpis{grid-template-columns:1fr 1fr}
nav,.line{align-items:flex-start}button,select{padding:7px 8px;font-size:13px}.opts{gap:5px}.delta{grid-template-columns:1fr}th,td{font-size:13px;padding:8px 6px}
#primary tr>*:nth-child(4){display:none}.scroll:after{content:"표가 잘리면 옆으로 밀어 보세요.";display:block;text-align:left;color:#60777b;font-size:12px;padding-top:8px}
body{font-size:15px}.kpis,.eyebrow{font-size:12px}.legend{gap:5px 12px}th:first-child{white-space:normal;min-width:103px;max-width:145px}}
@media print{body{background:white}main{padding:0}section,header{break-inside:avoid}*{print-color-adjust:exact}.scroll{overflow:visible}th,td{font-size:12px}th:first-child{position:static}}
</style></head><body><main>
"""

_BODY = """
<noscript>대화형 비교표를 보려면 브라우저에서 자바스크립트를 켜 주세요.</noscript>
<nav aria-label="두 표의 공통 비교 조건">
  <div class="opts" role="group" aria-label="대조군">
    <strong>대조군</strong>
    <button data-control="C1" aria-pressed="true">C1 원문 유지</button>
    <button data-control="C2" aria-pressed="false">C2 빈도 변화</button>
    <button data-control="C3" aria-pressed="false">C3 위원회 구성 변화</button>
  </div>
  <label><strong>지표</strong>
    <select id="metric"><option value="auc">ROC AUC</option><option value="paired_win">같은 단어 승률</option></select>
  </label>
</nav>
<p id="explain" aria-live="polite"></p>
<section>
  <span class="over">01　주요 비교</span>
  <h2>비슷한 단어 사이의 작은 변화를 구분했을까?</h2>
  <p class="note">가까운 기증어를 쓴 조건에서 주입률 __RATES__의 결과를 같은 비중으로 평균했습니다. 막대는 95% 구간이고 점은 추정치입니다.</p>
  <div id="primary" class="scroll"></div>
  <h3 id="difference">추가 학습 KLUE의 점수 차이</h3>
  <div id="contrasts" class="delta"></div>
  <p class="note">차이는 추가 학습 KLUE의 PRT 점수에서 비교 모델의 점수를 뺀 값입니다. 차이의 95% 구간이 0을 포함하면 이 표본에서 어느 쪽이 앞서는지 판단하기 어렵습니다.</p>
</section>
<section>
  <span class="over">02　주입률별 비교</span>
  <div class="line">
    <h2 id="curveTitle">주입률에 따른 모델별 점수</h2>
    <label>기증어 <select id="tier"><option value="near">가까운 단어</option><option value="random">무작위 단어</option></select></label>
  </div>
  <p class="note" id="tierText"></p>
  <div class="legend" id="legend" role="group" aria-label="그래프에 표시할 모델"></div>
  <svg id="chart" role="img" aria-labelledby="curveTitle" aria-describedby="selection"></svg>
  <p class="note" id="selection" aria-live="polite"></p>
  <div class="scroll" id="trend"></div>
  <p class="note">확인란으로 그래프의 선을 켜고 끌 수 있습니다. 표에는 모든 모델이 표시됩니다. 주입률은 한쪽 진영에서 교체한 목표어 문장의 비율입니다.</p>
</section>
"""

_JS = """<script>
'use strict';
const node=id=>document.getElementById(id);
const report=JSON.parse(node('data').textContent);
const names=Object.keys(report.labels),levels=report.levels;
const colors=['#006b56','#3360b1','#cd4a1c','#6b409a','#926100','#166c8a','#6e737e'];
const palette=n=>colors[names.indexOf(n)%colors.length];
const controls=Array.from(document.querySelectorAll('[data-control]'));
const explanations={
 C1:'C1은 두 진영의 원문을 그대로 둡니다. 편집한 경우와 원래의 차이를 가려내는지 봅니다.',
 C2:'C2는 목표어가 든 문장을 무작위로 덜어 냅니다. 쓰임을 바꾼 경우와 단순한 빈도 감소를 구분하는지 봅니다.',
 C3:'C3는 목표어가 가장 많이 나온 위원회 집단에서만 문장을 일부 뺍니다. 주제 구성과 빈도가 함께 바뀔 수 있습니다.'
};
const diffs={tuned_prt_minus_tr:'M2 · TR 대비',tuned_prt_minus_base_prt:'기본 KLUE · PRT 대비'};
let control='C1';
const metric=()=>node('metric').value;
const label=()=>metric()==='auc'?'ROC AUC':'같은 단어 승률';
const display=(v,signed=false)=>v==null?'—':(signed&&v>0?'+':'')+v.toFixed(3);
const fmtCI=(ci,signed=false)=>ci?'['+ci.map(v=>display(v,signed)).join(', ')+']':'산출 불가';
const rate=p=>Math.round(100*Number(p))+'%';
function add(parent,tag,text) {
 const n=document.createElement(tag); if(text!==undefined)n.textContent=text; parent.appendChild(n);return n;
}
function makeTable(id,title,headers) {
 const block=node(id);block.replaceChildren();
 const table=add(block,'table');table.setAttribute('aria-label',title);
 const tr=add(add(table,'thead'),'tr');
 headers.forEach(h=>add(tr,'th',h).scope='col');
 return add(table,'tbody');
}
function nameCell(row,n) {
 if(n==='tuned_prt')row.className='emph';
 add(row,'th',report.labels[n]).scope='row';
}
function primary() {
 const main=report.primary,key=metric(),scores=main.controls[control];
 const subtitle=key==='auc'?'주입률별로 문맥을 교체한 항목과 대조군 항목을 하나씩 뽑을 때 교체한 쪽의 점수가 더 높을 확률을 구합니다.':'주입률별로 목표어와 시드가 같은 항목을 짝지어 문맥을 교체한 쪽이 대조군보다 점수가 높은 비율을 구합니다.';
 node('explain').textContent=explanations[control]+' '+subtitle+' 동점은 절반을 더하며 0.500은 무작위 수준입니다.';
 const body=makeTable('primary','가까운 기증어에서의 주요 비교',['모델',label(),'95% 구간','']);
 const scale=add(body.parentNode.querySelector('th:last-child'),'div');scale.className='scale';
 for(const mark of ['0','0.5','1'])add(scale,'span',mark);
 for(const n of names) {
  const row=add(body,'tr'),v=scores[n][key],ci=scores[n][key+'_ci95'];
  nameCell(row,n);
  add(row,'td',display(v));add(row,'td',fmtCI(ci));
  const bar=add(add(row,'td'),'div');bar.className='interval';bar.style.color=palette(n);
  bar.setAttribute('aria-hidden','true');
  if(ci){const span=add(bar,'i');span.style.left=100*ci[0]+'%';span.style.width=100*(ci[1]-ci[0])+'%'}
  add(bar,'b').style.left=100*v+'%';
 }
 const contrasts=node('contrasts');contrasts.replaceChildren();
 for(const [slug,title] of Object.entries(diffs)) {
  const item=main.contrasts[control][slug];if(!item)continue;
  const box=add(contrasts,'div');add(box,'span',title);
  add(box,'strong',display(item[key],true));add(box,'small','95% 구간 '+fmtCI(item[key+'_ci95'],true));
 }
 if(!contrasts.childElementCount)add(contrasts,'p','모델 간 차이를 계산할 자료가 부족합니다.');
}
const toggles=new Map();
function legend() {
 const container=node('legend');
 for(const n of names){
  const item=add(container,'label');
  const check=add(item,'input');check.type='checkbox';check.style.accentColor=palette(n);
  check.checked=['tr','base_prt','tuned_prt'].includes(n);
  add(item,'i').style.backgroundColor=palette(n);add(item,'span',report.labels[n]);
  toggles.set(n,check);check.onchange=trend;
 }
 if(!Array.from(toggles.values()).some(c=>c.checked))toggles.get(names[0]).checked=true;
 const btn=add(container,'button','모두 표시');
 btn.onclick=()=>{for(const c of toggles.values())c.checked=true;trend()};
}
function draw(curves){
 const svg=node('chart'),width=Math.max(255,Math.floor(svg.getBoundingClientRect().width));
 const height=width<450?238:290,L=40,R=19,T=15,B=34;
 svg.replaceChildren();svg.setAttribute('viewBox','0 0 '+width+' '+height);
 svg.setAttribute('height',height);
 function el(name,attrs,text){
  const item=document.createElementNS('http://www.w3.org/2000/svg',name);
  for(const [k,v] of Object.entries(attrs))item.setAttribute(k,v);
  if(text!==undefined)item.textContent=text;svg.appendChild(item);return item;
 }
 const x=p=>L+(Number(p)-0.05)/0.45*(width-L-R),y=v=>T+(1-v)*(height-T-B);
 const label={fill:'#3a5960','font-size':width<400?10:12,'text-anchor':'middle'};
 for(const v of [0,.25,.5,.75,1]){
  el('line',{x1:L,x2:width-R,y1:y(v),y2:y(v),stroke:v===.5?'#748996':'#dbe4e5','stroke-dasharray':v===.5?'5 4':'none'});
  el('text',{...label,x:L-9,y:y(v)+4,'text-anchor':'end'},v.toFixed(2));
 }
 for(const p of levels){
  el('text',{...label,x:x(p),y:height-10},rate(p));
  el('line',{x1:x(p),x2:x(p),y1:T,y2:height-B,stroke:'#dbe4e5','stroke-dasharray':'3 4'});
 }
 let count=0;
 for(const n of names){
  if(!toggles.get(n).checked)continue;
  count++;
  const pts=levels.map((p,i)=>[x(p),y(curves[n][i])]);
  el('polyline',{points:pts.map(a=>a.join(',')).join(' '),fill:'none',stroke:palette(n),
   'stroke-width':2.7,'stroke-linejoin':'round','stroke-dasharray':n.endsWith('_apd')?'7 4':n==='freq'?'3 4':'none'});
  pts.forEach(([cx,cy],i)=>{
   const dot=el('circle',{cx,cy,r:4.7,fill:palette(n),stroke:'#fff','stroke-width':1.4});
   const hint=document.createElementNS('http://www.w3.org/2000/svg','title');
   hint.textContent=report.labels[n]+' · '+rate(levels[i])+' · '+display(curves[n][i]);
   dot.appendChild(hint);
  });
 }
 if(!count)el('text',{...label,x:width/2,y:height/2-15},'모델을 선택해 주세요.');
}
function trend(){
 const key=metric(),tier=node('tier').value,table=report.byTier[tier];
 node('tierText').textContent=(tier==='near'?'통합 문맥에서 목표어와 가까운 순위 11~50위의 단어를 고릅니다.':'가까운 50개를 제외한 후보 중에서 무작위로 고릅니다.')+' 두 조건 모두 목표어와 받침 부류가 같은 명사를 씁니다.';
 node('selection').textContent=control+' · '+label()+' · 진영별 원문 '+report.perCamp+'개 중 '+levels.map(p=>Math.round(Number(p)*report.perCamp)).join(' · ')+'개를 차례로 교체한 조건입니다. 가로 점선은 0.500입니다.';
 const body=makeTable('trend','주입률별 모델 비교',['모델',...levels.map(rate)]);
 const curves={};
 for(const n of names){
  const row=add(body,'tr');nameCell(row,n);
  curves[n]=levels.map(p=>table[p].controls[control][n][key]);
  curves[n].forEach(v=>add(row,'td',display(v)));
 }
 draw(curves);
}
function refresh(){primary();trend()}
controls.forEach(b=>b.onclick=()=>{
 control=b.dataset.control;
 controls.forEach(c=>c.setAttribute('aria-pressed',String(c===b)));
 refresh();
});
node('metric').onchange=refresh;node('tier').onchange=trend;
legend();refresh();
window.addEventListener('resize',trend);
window.addEventListener('beforeprint',trend);
</script></body></html>"""


if __name__ == "__main__":
    main()
