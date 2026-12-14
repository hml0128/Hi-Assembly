"""Build a self-contained Korean annotation form from make_blind_pairs.py output."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

PUBLIC = ("pair_id", "text_A", "text_B")
RATINGS = ("meaning_0_4", "same_topic", "stance_A", "stance_B", "criterion_A", "criterion_B")


def render(source: Path) -> str:
    pairs, seen = [], set()
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if sorted(reader.fieldnames or []) != sorted(PUBLIC + RATINGS):
            raise ValueError("make_blind_pairs.py에서 만든 blind_pairs.csv만 입력하세요.")
        for row in reader:
            pid = row["pair_id"]
            if None in row or not re.fullmatch(r"P[0-9]+", pid or "") or pid in seen:
                raise ValueError(f"잘못된 행 또는 중복된 쌍 번호입니다. CSV {reader.line_num}행")
            if any(not (row[k] or "").strip() for k in PUBLIC):
                raise ValueError(f"발언이 비어 있습니다. CSV {reader.line_num}행")
            seen.add(pid)
            # Do not carry another rater's answers into the generated form.
            pairs.append({k: row[k] for k in PUBLIC})
    if not pairs:
        raise ValueError("평가할 발언 쌍이 없습니다.")
    data = json.dumps(pairs, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(data.encode("utf-8")).hexdigest()
    # HTML parses </script> even in a JSON string. Insert escaped data LAST.
    safe = data.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    return PAGE.replace("__DIGEST__", digest).replace("__PAIRS__", safe)


PAGE = r"""<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>국회 발언 의미 평가</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172f3a;--muted:#4c6672;--line:#cedadf;--accent:#006451;--paper:#fff}
body{margin:0;background:#f3f6f6;color:var(--ink);font:16px/1.6 "Pretendard","Malgun Gothic",sans-serif;word-break:keep-all;overflow-wrap:anywhere}
main{width:min(1100px,94%);margin:24px auto 40px}
h1,h2,p,fieldset{margin:0}h1{font-size:1.62rem;letter-spacing:-.04em}h2{font-size:1rem}
.flex,.choices{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.split{justify-content:space-between}
.muted,small,footer{color:var(--muted);font-size:.87rem}
button,input{font:inherit;color:inherit}button,.choices span,input[type=text]{padding:8px 14px;background:white;border:1px solid var(--line);border-radius:8px}
button,.choices label,summary{cursor:pointer;font-weight:600}button{font-size:.91rem}
button:hover:enabled,.choices span:hover{border-color:var(--accent);background:#edf7f4}
button.primary,.choices input:checked+span,button.primary:hover:enabled{background:var(--accent);border-color:var(--accent);color:white}
button:disabled{opacity:.48;cursor:default}
:focus-visible,.choices input:focus-visible+span{outline:3px solid #d28b22;outline-offset:3px}
details{margin:16px 0;padding:11px 16px;background:#e3f0ec;border-radius:10px}
summary{color:#005c4b}details p{margin-top:8px;font-size:.94rem}
progress{accent-color:var(--accent);width:100%;height:10px;display:block;margin:8px 0 18px}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
article,.panel{background:var(--paper);border:1px solid #dce5e8;border-radius:14px;padding:18px 20px}
article h2{display:inline-block;font-size:.87rem;letter-spacing:.03em;color:#35566b}
article p{font-size:1.12rem;line-height:1.9;margin-top:6px;white-space:pre-wrap}
mark{background:#ffe892;color:inherit;font-weight:bold;border-radius:4px;padding:2px 3px}
.panel{margin:16px 0}fieldset{border:0;min-width:0;padding:0}legend{font-size:1rem;font-weight:700;padding:0;margin-bottom:8px}
.choices input{position:absolute;opacity:0;width:1px;height:1px}.choices span{display:block;font-size:.94rem;font-weight:500}
.block{margin-top:16px}.block:first-child{margin-top:0}
.reason{display:flex;gap:6px}.reason input{flex:1;min-width:0}
.reason button{white-space:nowrap}
.label{display:block;font-size:.92rem;font-weight:600;margin:12px 0 6px}
nav{padding:14px 0 12px}footer{border-top:1px solid var(--line);padding:12px 0}
#status{font-size:.87rem;color:var(--accent)}#status.warn{color:#934100;font-weight:600}
@media(max-width:760px){main{margin-top:14px}.two{grid-template-columns:1fr;gap:10px}article,.panel{padding:14px}button,.choices span{padding:8px 10px}h1{font-size:1.36rem}.tools{width:100%}.tools button{flex:auto}}
</style>
<main>
 <header class="flex split">
  <div><h1>국회 발언 의미 평가</h1><p class="muted">강조된 말이 두 발언에서 얼마나 비슷한 뜻으로 쓰였나요?</p></div>
  <div class="flex tools">
   <button id="save">중간 저장</button><button id="load">이어 하기</button>
   <input id="file" type="file" accept=".json,application/json" hidden>
   <button id="export" class="primary">평가 CSV 받기</button>
  </div>
 </header>
 <details>
  <summary>평가 방법과 예시 · 저장 안내 · 단축키</summary>
  <p><b>뜻과 입장을 따로 판단하세요.</b> 예를 들어 “이 기준은 공정하다”와 “이 기준은 공정하지 않다”에서 공정은 같은 뜻입니다. 평가가 반대여도 의미는 4점입니다. “공정하지 않다고 볼 수 없다”처럼 부정이 겹치면 문장 전체의 취지를 읽어 주세요.</p>
  <p>1은 전혀 다른 뜻, 2는 일부만 관련된 뜻, 3은 매우 유사하나 강조점이 다른 뜻, 4는 같은 뜻입니다. 근거가 부족하면 0을 고르세요. 발언이 서로 다른 의제를 다뤄도 같은 뜻일 수 있습니다.</p>
  <p>입장은 각 발언에서 다루는 정책이나 주장에 대한 태도입니다. 양쪽 평가가 함께 있으면 혼합, 설명에 그치면 중립, 알기 어려우면 불명을 선택하세요. 판단 기준에는 해당 단어가 무엇을 가리키는지 보여 주는 짧은 말이나 구절을 적어 주세요. 예를 들어 ‘채용 절차의 투명성’입니다.</p>
  <p>〔가림〕은 정당명·인명·시점 등의 단서를 가린 자리입니다. 가린 부분을 추측하지 말고 보이는 문맥만 사용하세요. 여섯 항목을 모두 채우면 한 쌍이 완료됩니다.</p>
  <p><b>중간 저장</b>으로 JSON 파일을 받은 뒤 <b>이어 하기</b>로 같은 세트에서 불러올 수 있습니다. 자동 저장은 브라우저에 따라 제한되거나 같은 기기에서 다른 평가자와 공유될 수 있습니다. 평가자별로 별도 브라우저 프로필을 사용하고 종료 전 파일을 저장하세요. 제출할 때는 <b>평가 CSV 받기</b>를 누르세요.</p>
  <p>숫자 0~4로 의미를 선택합니다. ← 이전 쌍 · → 다음 쌍. 글을 입력하거나 선택 항목에 초점이 있으면 기본 키 동작을 유지합니다.</p>
 </details>
 <div class="flex split"><strong id="position" tabindex="-1" aria-live="polite"></strong><span id="count"></span><span id="status" role="status"></span></div>
 <progress id="bar" aria-label="평가 완료율"></progress>
 <section class="two" id="passages" aria-label="평가할 발언">
  <article><h2>발언 A</h2><p id="text_A"></p></article>
  <article><h2>발언 B</h2><p id="text_B"></p></article>
 </section>
 <section class="panel" id="shared" aria-label="두 발언 비교"></section>
 <section class="two" id="individual" aria-label="개별 발언의 입장과 판단 기준"></section>
 <nav class="flex split" aria-label="발언 탐색"><button id="prev">← 이전</button><button id="missing">미완료 쌍 찾기</button><button id="next" class="primary">다음 →</button></nav>
 <footer class="flex split"><span>발언 출처 · 국회사무처 국회회의록시스템</span><span id="set"></span></footer>
</main>
<script id="pairs" type="application/json">__PAIRS__</script>
<script>
'use strict';
const el = id => document.getElementById(id);
const pairs = JSON.parse(el('pairs').textContent);
const digest = '__DIGEST__', key = 'hi-assembly:ratings:v1:' + digest;
const setName = digest.slice(0,10);
const levels = ['전혀 다른 뜻','약간 관련','매우 유사','같은 뜻','판단 불가'];
const stance = ['찬성','반대','중립','혼합','불명'];
const options = {meaning_0_4:['1','2','3','4','0'],
  same_topic:['동일 안건','같은 분야 다른 안건','다른 분야','불명'], stance_A:stance, stance_B:stance};
const fields = [...Object.keys(options),'criterion_A','criterion_B'];
let index = 0;
let answers = pairs.map(p => Object.fromEntries([['pair_id',p.pair_id],...fields.map(k=>[k,''])]));
const complete = r => fields.every(k=>r[k].trim() !== '');
el('set').textContent = '평가 세트 ' + setName;
function statusText(message, warn=false){
  el('status').textContent=message;
  el('status').classList.toggle('warn',warn);
}
function progress(){
  const done = answers.filter(complete).length;
  el('count').textContent='완료 ' + done + ' / ' + pairs.length + '쌍';
  el('bar').max=pairs.length;
  el('bar').value=done;
  el('missing').disabled=done===pairs.length;
  el('missing').textContent=done===pairs.length ? '모두 완료 · CSV를 받으세요' : '미완료 쌍 찾기';
}
function snapshot(){return JSON.stringify({version:1,digest,index,answers})}
function save(){
  progress();
  try{localStorage.setItem(key,snapshot());statusText('이 브라우저에 자동 저장됨')}
  catch{statusText('자동 저장 불가 · 중간 저장을 이용하세요',true)}
}
function restore(text){
  const obj = JSON.parse(text);
  if(obj.version!==1 || obj.digest!==digest || !Number.isInteger(obj.index) ||
     !pairs[obj.index] || !Array.isArray(obj.answers) || obj.answers.length!==pairs.length)
    throw new Error('set');
  const clean = obj.answers.map((row,i)=>{
    if(row.pair_id!==pairs[i].pair_id) throw new Error('pair');
    const out = {pair_id:row.pair_id};
    for(const field of fields){
      const v=row[field];
      if(typeof v!=='string' || v.length>120 || (v && options[field] && !options[field].includes(v)))
        throw new Error('value');
      out[field]=v;
    }
    return out;
  });
  answers=clean;
  index=obj.index;
}
function add(parent,tag,text=''){
  const n=document.createElement(tag);n.textContent=text;parent.append(n);return n;
}
function choices(parent,field,title){
  const group=add(parent,'fieldset');group.className='block';
  add(group,'legend',title);
  const wrap=add(group,'div');wrap.className='choices';
  options[field].forEach((value,i)=>{
    const label=add(wrap,'label');
    const radio=add(label,'input');
    radio.type='radio';radio.name=field;radio.value=value;radio.autocomplete='off';
    radio.onchange=()=>{answers[index][field]=value;save()};
    add(label,'span',field==='meaning_0_4' ? value+' · '+levels[i] : value);
  });
}
choices(el('shared'),'meaning_0_4','1. 강조된 말의 뜻은 얼마나 비슷한가요?');
choices(el('shared'),'same_topic','2. 두 발언은 어떤 안건을 다루나요?');
for(const side of ['A','B']){
  const panel=add(el('individual'),'article');
  choices(panel,'stance_'+side,'발언 '+side+'의 입장');
  const name='criterion_'+side;
  const label=add(panel,'label','발언 '+side+'의 의미 판단 기준');
  label.className='label';label.htmlFor=name;
  const wrap=add(panel,'div');wrap.className='reason';
  const input=add(wrap,'input');input.type='text';input.id=name;input.maxLength=120;
  input.placeholder='근거가 되는 단어나 구절';input.autocomplete='off';
  input.oninput=()=>{answers[index][name]=input.value;save()};
  const unknown=add(wrap,'button','불명');
  unknown.setAttribute('aria-label','불명 · 발언 '+side+'의 의미 판단 기준');
  unknown.onclick=()=>{input.value='불명';input.oninput()};
}
function displayText(fragment){
  // The 80-character excerpt can start or end partway through a masking token.
  return fragment.replace(/^…(?:가림〕|림〕|〕)/,'…〔가림〕')
                 .replace(/(?:〔가림|〔가|〔)…$/,'〔가림〕…');
}
function show(){
  const pair=pairs[index];
  el('position').textContent='현재 '+(index+1)+' / '+pairs.length+'쌍';
  for(const side of ['A','B']){
    const box=el('text_'+side);
    box.replaceChildren();
    const text=displayText(pair['text_'+side]);
    for(const part of text.split(/(【[^】]+】)/g)){
      if(part.startsWith('【') && part.endsWith('】')) add(box,'mark',part.slice(1,-1));
      else box.append(document.createTextNode(part));
    }
    el('criterion_'+side).value=answers[index]['criterion_'+side];
  }
  document.querySelectorAll('input[type=radio]').forEach(r=>r.checked=answers[index][r.name]===r.value);
  el('prev').disabled=index===0;el('next').disabled=index===pairs.length-1;
  progress();
}
function move(to){
  if(to<0 || to>=pairs.length)return;
  index=to;show();save();
  el('position').focus({preventScroll:true});
  el('position').scrollIntoView({block:'nearest'});
}
el('prev').onclick=()=>move(index-1);
el('next').onclick=()=>move(index+1);
el('missing').onclick=()=>{
  for(let n=1;n<=pairs.length;n++){
    const i=(index+n)%pairs.length;
    if(!complete(answers[i])){move(i);break}
  }
};
document.addEventListener('keydown',e=>{
  if(e.altKey || e.ctrlKey || e.metaKey || e.isComposing || e.target.tagName==='INPUT')return;
  if(e.key==='ArrowLeft' || e.key==='ArrowRight'){
    e.preventDefault();move(index+(e.key==='ArrowLeft'?-1:1));
  }else if(options.meaning_0_4.includes(e.key)){
    e.preventDefault();answers[index].meaning_0_4=e.key;show();save();
  }
});
function download(content,type,extension){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([content],{type}));
  a.download='ratings-'+setName+'.'+extension;
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
el('save').onclick=()=>download(snapshot(),'application/json','json');
el('load').onclick=()=>el('file').click();
el('file').onchange=async e=>{
  const file=e.target.files[0];e.target.value='';
  if(!file)return;
  try{
    const text=await file.text();
    if(answers.some(r=>fields.some(k=>r[k])) && !confirm('현재 응답을 저장 파일의 응답으로 바꿀까요?'))return;
    restore(text);show();save();
  }catch{statusText('불러오기 실패 · 같은 세트의 중간 저장 JSON을 선택하세요',true)}
};
function csvCell(s){
  if(/^\s*[=+\-@]/.test(s))s="'"+s;
  return '"'+s.replace(/"/g,'""')+'"';
}
el('export').onclick=()=>{
  const columns=['pair_id',...fields];
  const rows=[columns,...answers.map(a=>columns.map(k=>a[k]))];
  download('\ufeff'+rows.map(row=>row.map(csvCell).join(',')).join('\r\n')+'\r\n','text/csv;charset=utf-8','csv');
};
try{
  const old=localStorage.getItem(key);
  if(old){restore(old);statusText('이 브라우저에서 이전 응답을 불러왔습니다')}
  else statusText('입력하면 이 브라우저에 저장됩니다');
}catch{statusText('자동 불러오기 불가 · 중간 저장을 이용하세요',true)}
show();
</script>
</html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.suffix.lower() not in (".html", ".htm") or args.input.resolve() == args.out.resolve():
        ap.error("다른 이름의 HTML 파일을 지정하세요.")
    try:
        page = render(args.input)
    except ValueError as exc:
        ap.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
