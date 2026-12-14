"""Render a portable, self-contained Korean comparison from the two pilot runs."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(folder):
    reports = []
    for year in (2017, 2022):
        run = json.loads((folder / f"{year}.json").read_text(encoding="utf-8"))
        checks = json.loads((folder / f"{year}_permutations.json").read_text(encoding="utf-8"))
        for term, data in run["terms"].items():
            test = checks[term]
            for split in ("pre_unseen", "post_unseen"):
                if abs(test[split]["auc"] - data["models"]["logit"][split]["auc"]) > 1e-9:
                    raise ValueError(f"Rerun the permutation check for {year}")
            data["test"] = test
        reports.append(run)
    payload = json.dumps(reports, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (folder / "report.html").write_text(HTML.replace("__DATA__", payload), encoding="utf-8")


HTML = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>정권 교체 전후 국회 발언 비교 · Hi-Assembly</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5f0;color:#182d33;font:16px/1.65 'Malgun Gothic',sans-serif;word-break:keep-all}
main{max-width:1030px;margin:auto;padding:44px 24px 60px}h1,h2,p{margin:0}h1{font-size:clamp(26px,4vw,40px);letter-spacing:-.055em;line-height:1.35;margin:12px 0}h2{font-size:21px;letter-spacing:-.04em;margin-bottom:6px}
header{padding-bottom:22px;border-bottom:2px solid}header b{font:700 13px/1.3 Arial;letter-spacing:.13em;color:#006a61}
header p,#counts{color:#465e62}#counts{display:flex;gap:6px 24px;flex-wrap:wrap;font-size:14px;margin-top:18px}#counts b{color:#132f36;font-size:19px}
section{margin:24px 0 0;background:#fff;border:1px solid #d9e1de;border-radius:14px;padding:24px}
.controls{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
select{border:1px solid #99aea9;color:#123d39;background:white;border-radius:6px;padding:9px;font:inherit;font-weight:bold}
small,.note{font-size:14px;color:#486166}.note{margin-top:12px}.row{display:grid;grid-template-columns:118px 55px 1fr 165px;align-items:center;font-size:14px;gap:10px}
.term{margin:14px 0;border-top:1px solid #e2e7e6;padding-top:13px;display:grid;gap:3px}
.term b{font-size:16px}.flag{color:#864415;font-size:12px}.track{position:relative;height:23px;background:linear-gradient(90deg,#eef1f1 0 49.85%,#7d9495 49.85% 50.15%,#eef1f1 50.15% 100%);border-radius:3px}
.line{height:3px;background:currentColor;position:absolute;top:10px}.dot{position:absolute;background:currentColor;height:12px;width:12px;border:2px solid white;box-shadow:0 0 0 1px currentColor;top:5px;border-radius:50%;transform:translateX(-50%)}
.pre{color:#295a91}.post{color:#007064}.nums,table{font-variant-numeric:tabular-nums}.nums{text-align:right}.axis{display:flex;justify-content:space-between;color:#526569;font-size:12px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;margin-top:15px;white-space:nowrap;font-size:14px}th,td{text-align:right;padding:8px;border-bottom:1px solid #e1e7e5}th{background:#eef3f1;color:#385256}
td:first-child,th:first-child{text-align:left}summary{cursor:pointer;font-weight:700;font-size:17px}details+details{margin-top:17px}
footer{font-size:13px;margin-top:20px;color:#466065}
@media(min-width:721px){.row{grid-template-columns:142px 55px 1fr 165px}.flag{white-space:nowrap}}
@media(max-width:720px){main{padding:26px 12px}section{padding:16px 12px}.row{grid-template-columns:40px 1fr 104px;gap:7px;font-size:12px}.row>div:first-child{display:none}.term b{font-size:15px}.term .row:first-child>div:first-child{display:block;grid-column:1/-1}.nums small{font-size:11px;display:block}.flag{margin-left:8px}.controls{margin-bottom:10px}select{max-width:100%;font-size:14px}.scroll:after{content:"표를 옆으로 밀어 나머지 열도 확인하세요.";font-size:12px;color:#486166}}
@media(max-width:720px){header b{font-size:11px;letter-spacing:.04em}.row{grid-template-columns:47px 1fr 104px}.row>span{white-space:nowrap}}
@media print{body{background:white}section,.term{break-inside:avoid}*{print-color-adjust:exact}}
</style>
<main>
<header><b>HI-ASSEMBLY　 /　 20·21대 국회　 /　 예비 분석</b>
<h1>정권이 바뀐 뒤에도 발언에서 진영이 드러날까?</h1>
<p>정권 교체 전 발언으로만 모델을 학습했습니다. 평가할 의원의 발언은 학습에서 모두 뺐습니다.</p>
<div id="counts"></div></header>
<section>
<div class="controls"><h2>단어 주변 표현으로 진영 구분하기</h2>
<select id="model" aria-label="분류 모델 선택">
<option value="logit">전체 문맥 · 로지스틱 회귀</option><option value="svm">전체 문맥 · 선형 SVM</option>
<option value="without_cues">찬반·부정 등 단서 제외</option><option value="cues">찬반·부정 등 단서만</option>
<option value="frequency">발언 길이 대비 등장 횟수</option><option value="majority">다수 진영 예측</option></select></div>
<small>점은 의원 단위로 계산한 AUC, 선은 95% 구간입니다. 0.50은 무작위 수준이고, 0.50보다 낮으면 순위가 반대로 기울었다는 뜻입니다.</small>
<div id="chart" aria-live="polite"></div>
<p class="note">전후 모두 같은 방향으로 점수를 매겼습니다. 95% 구간은 고정된 예측값에서 의원을 1,000번 다시 뽑아 구했습니다. ‘표본 부족’은 진영·시기별 네 집단 중 한 곳이라도 용례 100회 또는 의원 30명에 못 미친 경우입니다.</p>
</section>
<section><h2>같은 의원이 같은 회의에서 한 다른 발언도 구분될까?</h2>
<small>길이를 맞출 수 있는 발언만 남겨, 목표어 주변과 세 단어가 모두 없는 대조 발언에 각각 로지스틱 회귀를 학습했습니다.</small>
<div id="match" class="scroll"></div>
<p class="note">차이는 목표어 주변 AUC에서 대조 발언 AUC를 뺀 값입니다. 구간에 0이 들어가면 이 비교만으로 어느 쪽이 더 잘 구분되는지 판단하기 어렵습니다. 같은 회의 안에서도 의제는 다를 수 있습니다.</p></section>
<section>
<details><summary>발언량과 의원 수 확인하기</summary><div class="scroll" id="cells"></div><p class="note">용례는 반복 출현을 포함합니다. 분류에는 각 발언에서 처음 나온 문맥 한 개를 사용합니다.</p></details>
<details><summary>로지스틱 회귀의 순열검정 결과</summary><div class="scroll" id="tests"></div>
<p id="perm" class="note"></p></details>
<details><summary>문맥 간 거리 확인하기</summary><div class="scroll" id="dist"></div>
<p class="note">PRT는 두 진영의 평균 벡터 사이 거리, APD는 서로 다른 진영의 발언 쌍 사이 평균 거리입니다. 마지막 열은 진영 간 차이를 나타내는 벡터가 교체 전후 비슷한 방향을 가리키는지 보여 줍니다. 두 시기의 TF-IDF를 합쳐 계산한 기술 통계입니다. 언어모델의 임베딩은 사용하지 않았습니다.</p></details>
</section>
<footer>국회사무처 국회회의록시스템 · 교체일은 각 연도 5월 10일 · 예결특위 전체회의와 본회의·국정감사 표본 · 진영 예측만으로 단어의 뜻이나 정권 교체의 인과 효과를 판정할 수 없습니다.</footer>
</main>
<script>
const reports=__DATA__, el=id=>document.getElementById(id);
const entries=reports.flatMap(d=>Object.entries(d.terms).map(([term,x])=>[d.metadata.year+' '+term,x]));
const parts=[['pre_unseen','교체 전'],['post_unseen','교체 후']];
const fmt=x=>x==null?'—':x.toFixed(3),ci=x=>x?'['+x.map(fmt).join(', ')+']':'';
const sum=f=>reports.reduce((acc,r)=>acc+f(r.metadata),0).toLocaleString('ko');
el('counts').innerHTML='<span>회의 <b>'+sum(m=>m.parsed_meetings)+'</b>건</span><span>전체 발언 <b>'+sum(m=>m.parsed_speeches)+'</b>건</span><span>두 계열 의원 발언 <b>'+sum(m=>Object.values(m.speeches).flatMap(Object.values).reduce((a,b)=>a+b,0))+'</b>건</span>';
function render(){
const chart=entries.map(([title,x])=>'<div class="term">'+parts.map(([p,s],i)=>{
const m=x.models[el('model').value][p],c=m.ci95;
const line=c?'<i class="line" style="left:'+100*c[0]+'%;width:'+100*(c[1]-c[0])+'%"></i>':'';
return '<div class="row"><div>'+(i?'':'<b>'+title+'</b> '+(x.provisional_gate?'':'<span class="flag">표본 부족</span>'))+'</div><span>'+s+'</span><div class="track '+(i?'post':'pre')+'">'+line+'<i class="dot" style="left:'+100*m.auc+'%"></i></div><div class="nums"><strong>'+fmt(m.auc)+'</strong> <small>'+ci(c)+'</small></div></div>';
}).join('')+'</div>').join('');
el('chart').innerHTML=chart+'<div class="row"><div></div><span>AUC</span><div class="axis"><span>0</span><span>0.25</span><span>0.50</span><span>0.75</span><span>1</span></div></div>';
}
el('model').onchange=render;render();
function table(id,heads,rows){
el(id).innerHTML='<table><thead><tr>'+heads.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
const series=f=>entries.flatMap(([t,x])=>parts.map(([p,s],i)=>[t,s,...f(x,p,i?'post':'pre')]));
table('match',['연도·단어','시기','발언 쌍','목표어 주변','대조 발언','차이','차이의 95% 구간'],series((x,p,k)=>{
const d=x.contrasts.matched_target_minus_matched_control[p];return [x.matched_speeches[k],fmt(x.models.matched_target[p].auc),fmt(x.models.matched_control[p].auc),fmt(d.auc_delta),ci(d.ci95)];
}));
table('cells',['연도·단어','시기','민주 계열 용례','의원 수','보수 계열 용례','의원 수'],series((x,p,k)=>['democratic','conservative'].flatMap(c=>[x.cells[k][c].mentions,x.cells[k][c].speakers])));
table('tests',['연도·단어','시기','AUC','순열 95% 범위','p','Holm 보정 p'],series((x,p)=>{const a=x.test[p];return [fmt(a.auc),ci(a.null95),fmt(a.p),fmt(a.p_holm)];}));
el('perm').textContent='같은 평가 묶음과 전후 참여 유형 안에서 의원별 진영 표시를 '+entries[0][1].test.permutations+'번 섞고 다시 학습했습니다. 교체 전에는 높은 방향, 교체 후에는 양방향을 검정했습니다. 각 연도 6개 검정에 Holm 보정을 적용했습니다. 전후 차이 자체를 검정한 값은 아닙니다.';
table('dist',['연도·단어','PRT 전','PRT 후','APD 전','APD 후','전후 방향 코사인'],entries.map(([t,x])=>{const a=x.distances.all;return [t,...[a.pre.prt,a.post.prt,a.pre.apd,a.post.apd,a.signed_cosine].map(fmt)];}));
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/context_pilot")
    build(parser.parse_args().out)
