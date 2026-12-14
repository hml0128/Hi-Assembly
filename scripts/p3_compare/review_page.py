"""Render the two AI reviews of the masked 2017 development pairs, offline."""
from html import escape
import re


MEANINGS = {
    "0": "판단 불가", "1": "전혀 다른 뜻", "2": "약간 관련", "3": "매우 유사", "4": "같은 뜻",
}


def _passage(text):
    text = re.sub(r"^…(?:가림〕|림〕|〕)", "…〔가림〕", text)
    text = re.sub(r"(?:〔가림|〔가|〔)…$", "〔가림〕…", text)
    return escape(text).replace("【책임】", "<mark>책임</mark>")


def _number(x, digits=3):
    return "—" if x is None else f"{x:.{digits}f}"


def _card(row):
    a, b = row["reviewer_a"], row["reviewer_b"]
    scores = [r["meaning_0_4"] for r in (a, b)]
    unsure = "0" in scores
    mismatch = scores[0] != scores[1]
    status = "판단 유보" if unsure else "의미 점수 불일치" if mismatch else "의미 점수 일치"
    topics = [r["same_topic"] for r in (a, b)]
    same = topics == ["동일 안건", "동일 안건"]
    period = {"pre": "교체 전", "post": "교체 후"}[row["period"]]
    relation = {"within": "같은 진영", "between": "다른 진영"}[row["relation"]]

    def cells(label, values):
        return f'<tr><th scope="row">{label}</th><td>{values[0]}</td><td>{values[1]}</td></tr>'

    ratings = cells("뜻 유사도", [f"<b>{s}</b> · {MEANINGS[s]}" for s in scores])
    ratings += cells("안건", [escape(topic) for topic in topics])
    for side in "AB":
        ratings += cells(f"발언 {side}", [
            f'<span class="stance">{escape(r["stance_" + side])}</span> {escape(r["criterion_" + side])}'
            for r in (a, b)
        ])
    return f"""
<article data-check="{int(unsure or mismatch)}" data-same="{int(same)}"
         data-topic="{int(topics[0] != topics[1])}" data-period="{row['period']}"
         data-relation="{row['relation']}">
  <header><h2>{escape(row['pair_id'])}</h2><span>{period} · {relation}</span>
    <strong class="state">{status}</strong></header>
  <section class="quotes">
    <div><h3>발언 A</h3><p>{_passage(row['text_A'])}</p></div>
    <div><h3>발언 B</h3><p>{_passage(row['text_B'])}</p></div>
  </section>
  <table aria-label="두 AI의 뜻 유사도, 안건, 각 발언에 대한 입장과 의미 판단 근거">
    <thead><tr><th scope="col">평가</th><th scope="col">AI 1</th><th scope="col">AI 2</th></tr></thead>
    <tbody>{ratings}</tbody>
  </table>
  <dl>
    <div><dt>AI 평균 점수</dt><dd>{_number(row['mean_score'], 1)}</dd></div>
    <div><dt>TF-IDF 코사인</dt><dd>{_number(row['tfidf_cosine'])}</dd></div>
    <div><dt>단서 제외 코사인</dt><dd>{_number(row['without_cues_cosine'])}</dd></div>
    <div><dt>진영 분류 점수 차</dt><dd>{_number(row['margin_gap'])}</dd></div>
  </dl>
</article>"""


def build_page(rows) -> str:
    """Only project visible fields. No source identifiers or embedded data files."""
    cards = "".join(_card(row) for row in rows)
    return _PAGE.replace("__COUNT__", str(len(rows))).replace("__CARDS__", cards)


_PAGE = """<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>2017년 정권 교체 전후 ‘책임’ __COUNT__쌍 · AI 판정 비교</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f2f5f5;color:#17303e;font:16px/1.65 "Pretendard","Malgun Gothic",sans-serif;word-break:keep-all;overflow-wrap:anywhere}
main{width:min(1060px,94%);margin:32px auto}
h1,h2,h3,dl,dd,p{margin:0}h1{font-size:clamp(1.5rem,4vw,2.2rem);line-height:1.32;margin:6px 0 16px;letter-spacing:-.045em}
h2,h3{font-size:1rem}h3,small,summary{color:#006455;font-weight:700}
.intro{max-width:62em}.intro p{margin:5px 0}details{margin:14px 0;font-size:.93rem}
summary,button,select{cursor:pointer}
nav,header,.filters{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
nav{position:sticky;top:0;padding:12px 0;background:#f2f5f5;z-index:1;justify-content:space-between;border-bottom:1px solid #cddada}
button,select{font:inherit;font-size:.89rem;padding:8px 11px;background:white;border:1px solid #becfd0;border-radius:8px;color:inherit}
button[aria-pressed=true]{background:#006455;color:white;border-color:#006455}
:focus-visible{outline:3px solid #ce7715;outline-offset:3px}
#counter,footer,dt,header span{font-size:.86rem;color:#49616f}
article{margin:20px 0;background:white;padding:22px;border:1px solid #d7e1e3;border-radius:16px}
header{gap:12px}.state{font-size:.85rem;background:#e1f3ed;color:#005345;margin-left:auto;padding:4px 10px;border-radius:8px}
[data-check="1"] .state{background:#fff0d8;color:#8a4806}
.quotes{display:grid;grid-template-columns:1fr 1fr;gap:26px;margin:16px 0}
.quotes p{font-size:1.04rem;line-height:1.85;margin-top:4px}
mark{background:#ffe393;color:inherit;font-weight:bold;padding:1px 3px;border-radius:4px}
table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:.95rem}
th,td{padding:9px 12px;border-bottom:1px solid #dee8e9;text-align:left;vertical-align:top}
th:first-child{width:7.5rem}thead{background:#edf4f4}tbody th{font-size:.88rem;color:#45616c}
.stance{display:inline-block;border:1px solid #b9ced7;padding:0 5px;margin-right:3px;border-radius:5px;font-size:.8rem;color:#355265}
dl{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;padding-top:16px;text-align:center}
dl div:first-child{border-right:1px solid #d7e2e1}dd{font-size:1.18rem;font-weight:700;font-variant-numeric:tabular-nums}
#empty{text-align:center;padding:32px}
@media(max-width:780px){nav{position:static}main{margin:16px auto}article{padding:14px}.quotes{grid-template-columns:1fr;gap:12px}
th,td{padding:7px 4px}th:first-child{width:4.5rem}table{font-size:.88rem}dl{grid-template-columns:1fr 1fr}dl div:first-child{border:0}
button,select{padding:8px}header{gap:6px}.state{margin:0}}
@media print{nav{display:none}article{break-inside:avoid}body{background:white}}
</style>
<main>
 <section class="intro">
  <small>국회 회의록 · 개발 표본 · AI 판정 비교</small>
  <h1>2017년 정권 교체 전후 ‘책임’ __COUNT__쌍</h1>
  <p><strong>사람 평가를 포함하지 않습니다.</strong> 동일한 모델을 사용한 두 AI가 정당·발언자 등의 단서를 가린 문맥을 각각 읽고 판정했습니다. 시기와 진영 정보는 판정이 끝난 뒤 연결했습니다.</p>
  <p>발언 A와 B에서 <mark>책임</mark>이 무엇을 가리키는지 비교해 보세요. 표 안의 작은 상자는 발언자의 입장이고, 옆 문구는 AI가 그 뜻을 판단한 근거입니다.</p>
  <p><b>코사인 유사도와 진영 분류 점수 차는 뜻의 유사도를 직접 평가하지 않습니다.</b> 두 AI의 점수와 수치의 크기를 그대로 비교할 수 없습니다.</p>
  <details><summary>척도와 수치 읽는 법</summary>
   <p>1 전혀 다른 뜻 · 2 약간 관련 · 3 매우 유사 · 4 같은 뜻 · 0 판단 불가. 예를 들어 잘못의 책임을 인정하거나 부인해도 ‘책임’이 가리키는 뜻은 같을 수 있습니다.</p>
   <p>TF-IDF 코사인은 두 문맥에서 가중치를 준 어휘가 겹칠수록 높아집니다. 단서 제외 코사인은 일부 표현을 빼고 다시 측정한 값입니다. 진영 분류 점수 차는 분류기가 두 발언을 얼마나 다르게 판단했는지 나타냅니다. — 표시는 값이 없는 경우입니다.</p>
   <p>‘의미 불일치·유보’에는 두 점수가 다르거나 하나라도 0인 쌍을 포함합니다. ‘동일 안건’은 두 AI가 모두 동일 안건으로 평가한 쌍입니다. 〔가림〕은 원문 일부를 가린 표시입니다.</p>
  </details>
 </section>
 <nav aria-label="발언 쌍 필터">
  <div class="filters">
   <button data-filter="all" aria-pressed="true">전체</button>
   <button data-filter="check" aria-pressed="false">의미 불일치·유보</button>
   <button data-filter="same" aria-pressed="false">동일 안건</button>
   <button data-filter="topic" aria-pressed="false">안건 판정 불일치</button>
  </div>
  <div class="filters">
   <select id="period" aria-label="시기"><option value="">모든 시기</option><option value="pre">교체 전</option><option value="post">교체 후</option></select>
   <select id="relation" aria-label="두 발언의 진영 관계"><option value="">모든 진영 조합</option><option value="within">같은 진영</option><option value="between">다른 진영</option></select>
   <span role="status" id="counter">__COUNT__ / __COUNT__쌍</span>
  </div>
 </nav>
 <p id="empty" hidden>이 조건에 맞는 쌍이 없습니다. 전체를 눌러 필터를 초기화하세요.</p>
 __CARDS__
 <footer>발언 출처 · 국회사무처 국회회의록시스템</footer>
</main>
<script>
const cards=[...document.querySelectorAll('article')], buttons=document.querySelectorAll('button[data-filter]');
const byId=id=>document.getElementById(id);
const period=byId('period'), relation=byId('relation');
let selected='all';
function update(){
  let shown=0;
  for(const card of cards){
    const data=card.dataset;
    card.hidden=(selected!=='all' && data[selected]!=='1') ||
      (period.value && period.value!==data.period) || (relation.value && relation.value!==data.relation);
    if(!card.hidden)shown++;
  }
  byId('counter').textContent=shown+' / '+cards.length+'쌍';
  byId('empty').hidden=shown>0;
  const top=document.querySelector('.intro').getBoundingClientRect().bottom;
  if(top<0)window.scrollBy({top});
}
buttons.forEach(button=>button.onclick=()=>{
  selected=button.dataset.filter;
  if(selected==='all')period.value=relation.value='';
  buttons.forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
  update();
});
period.onchange=relation.onchange=update;
update();
</script>
</html>
"""
