"""Self-contained review of masked 책임 excerpts, grouped by agenda."""
from html import escape

if __package__:
    from .review_page import MEANINGS, _number, _passage
else:
    from review_page import MEANINGS, _number, _passage


TYPES = {"bill": "공식 단일 법안 토론", "issue": "동일 사건 후보", "fixed": "제도명 · 치매 국가책임제"}
MODELS = (
    ("tfidf", "형태소 TF-IDF"), ("char", "글자 2~4그램 TF-IDF"),
    ("base", "기본 KLUE-RoBERTa"), ("tuned", "추가 학습 KLUE"),
)


def _flags(row):
    a, b = row["reviewer_a"], row["reviewer_b"]
    scores = a["meaning_0_4"], b["meaning_0_4"]
    return (a["same_topic"] == b["same_topic"] == "동일 안건",
            "0" in scores or scores[0] != scores[1])


def _card(r, agenda):
    same, check = _flags(r)
    reviews = r["reviewer_a"], r["reviewer_b"]
    year = {2017: "2017", 2022: "2022"}[r["year"]]
    kind = TYPES[r["type"]]
    period = {"pre": "교체 전", "post": "교체 후"}[r["period"]]
    relation = {"within": "같은 진영", "between": "다른 진영"}[r["relation"]]
    verdict = "의미 점수 불일치" if check else "의미 점수 일치"
    if any(x["meaning_0_4"] == "0" for x in reviews):
        verdict = "의미 판단 유보"

    def reviewer(x, index):
        score = x["meaning_0_4"]
        evidence = "".join(
            f'<p><b>{side}</b><span class="tag">{escape(x["stance_" + side])}</span>'
            f'{escape(x["criterion_" + side])}</p>' for side in "AB"
        )
        return f"""<section class="rater">
          <h4>AI {index} <strong>{score} · {MEANINGS[score]}</strong>
              <span>{escape(x['same_topic'])}</span></h4>{evidence}</section>"""

    numbers = "".join(
        f'<div><dt>{label}</dt><dd>{_number(r[key])}</dd></div>' for key, label in MODELS
    )
    return f"""
<article data-same="{int(same)}" data-check="{int(check)}" data-agenda="{agenda}"
         data-kind="{r['type']}" data-period="{r['period']}" data-year="{year}" data-relation="{r['relation']}">
  <header>
    <div><small>{escape(r['pair_id'])} · {kind}</small><h2>{escape(r['title'])}</h2></div>
    <div class="meta">{year}년 {period} · {relation}</div>
  </header>
  <div class="two">
    <section class="quote"><h3>발언 A</h3><p>{_passage(r['text_A'])}</p></section>
    <section class="quote"><h3>발언 B</h3><p>{_passage(r['text_B'])}</p></section>
  </div>
  <div class="heading"><h3>두 AI의 의미 판정</h3>
    <span class="flag">{verdict}</span><b>평균 {_number(r['mean_score'], 1)}</b></div>
  <div class="two">{reviewer(reviews[0], 1)}{reviewer(reviews[1], 2)}</div>
  <h3 class="model">문맥 간 코사인 유사도</h3>
  <dl>{numbers}</dl>
</article>"""


def _overview(report):
    if not report:
        return ""
    selected = report["confirmed_no_fixed"]
    pairs = selected["usable"]
    stats = selected["correlations"]
    metrics = "".join(
        f"<div><dt>{label}</dt><dd>{_number(stats[tag]['spearman'])}</dd></div>"
        for tag, label in MODELS)
    matched = selected["meeting_balanced"]
    groups = selected["matched_groups"]
    if not matched:
        return ""
    topics = ", ".join(sorted({name.split("/", 1)[-1] for name in groups}))
    robustness = report["post_hoc_no_shared_member"]
    differences = ", ".join(f"{c['within_minus_between']:+.2f}" for c in robustness)
    return f"""<details><summary>분석 결과 보기 · 동일 안건에서 제도명을 제외한 {pairs}쌍</summary>
    <p>의원 {report["primary_unique_members"]}명의 문맥 {report["primary_unique_contexts"]}개를 썼습니다.
    아래 값은 전체 {pairs}쌍의 AI 평균 점수와 모델 유사도 사이의 순위 상관입니다. 1에 가까울수록 순위가 비슷합니다.</p>
    <dl>{metrics}</dl>
    <p>두 진영 조합을 모두 비교할 수 있는 회의는 {len(groups)}건입니다. 다룬 주제는 {escape(topics)}입니다.
    회의마다 같은 비중을 주면 AI 평균은 같은 진영 {matched["within"]["mean_score"]:.2f}점,
    다른 진영 {matched["between"]["mean_score"]:.2f}점입니다.</p>
    <p>서로 다른 네 의원만으로 두 쌍을 구성할 수 있는 비교는 {len(robustness)}개입니다.
    같은 진영 점수에서 다른 진영 점수를 빼면 각각 {differences}점입니다. 이 표본으로 전체 국회에 대한 결론을 내리기 어렵습니다.</p></details>"""


def build_page(rows, report=None) -> str:
    """Render only the public excerpts and the requested comparison fields."""
    rows = list(rows)
    titles = {title: i for i, title in enumerate(sorted({r["title"] for r in rows}))}
    options = "".join(f'<option value="{i}">{escape(t)}</option>' for t, i in titles.items())
    cards = "".join(_card(r, titles[r["title"]]) for r in rows)
    same = sum(_flags(r)[0] for r in rows)
    check = sum(_flags(r)[1] for r in rows)
    # Replace only template markers, never user-supplied text in a second pass.
    return PAGE.format_map(dict(count=len(rows), same=same, check=check,
                                options=options, cards=cards, overview=_overview(report)))


PAGE = """<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>국회 발언의 ‘책임’ · 2017년과 2022년 안건별 {count}쌍 비교</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f2f5f5;color:#17343b;font:16px/1.6 "Pretendard","Malgun Gothic",sans-serif;
word-break:keep-all;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}}
main{{width:min(1140px,94%);margin:26px auto}}
h1,h2,h3,h4,dd,p,dl{{margin:0}}
h1{{font-size:clamp(1.65rem,3.2vw,2.5rem);line-height:1.3;letter-spacing:-.05em}}
h2{{font-size:1.32rem;line-height:1.4;letter-spacing:-.025em}}h3,h4{{font-size:1rem}}
small,footer,dt,.meta,#counter{{font-size:.88rem;color:#48636a}}
.hero,header,nav,.heading,h4,.filters,.pager{{display:flex;align-items:center;gap:10px;flex-wrap:wrap}}
.hero,header,nav,.pager{{justify-content:space-between}}
.hero{{background:#103d40;color:white;padding:24px 28px;border-radius:16px;gap:20px}}
.hero p{{color:#bce9df;font-weight:600;margin-top:6px}}.hero h1{{margin-top:3px}}
.stats{{display:flex;gap:22px;flex-wrap:wrap}}.stats strong{{display:block;font-size:1.65rem;color:white}}
.stats div{{color:#d3e9e7;font-size:.9rem}}.stats div:last-child strong{{color:#ffe19a}}
.intro{{margin:14px 2px 4px}}details{{margin-top:6px;font-size:.94rem}}details p{{margin-top:6px}}
summary{{font-weight:bold;color:#006452}}
button,select,summary{{cursor:pointer}}button,select{{color:inherit;background:white;border:1px solid #bdcfcf;
border-radius:8px;font:inherit;font-size:.9rem;padding:7px 11px;min-height:40px;max-width:100%}}
button[aria-pressed=true]{{background:#006454;border-color:#006454;color:white}}
button:disabled{{opacity:.45;cursor:default}}:focus-visible{{outline:3px solid #dc8413;outline-offset:3px}}
nav{{padding:12px 0}}.filters{{width:100%;gap:8px}}
#agenda{{min-width:150px;flex:1}}#counter{{margin-left:auto}}.pager{{margin:0 0 10px;gap:6px}}
.pager[hidden],article[hidden]{{display:none}}
article{{background:white;border:1px solid #d4e0df;border-radius:15px;padding:20px 24px;margin-bottom:20px}}
header{{padding-bottom:14px;border-bottom:1px solid #dce5e5}}header>div:first-child{{flex:1 1 55%}}
.meta{{background:#ebf3f1;color:#195449;padding:5px 11px;font-weight:bold;border-radius:6px}}
.two{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
.quote{{padding:14px 0 4px}}.quote p{{font-size:1.09rem;line-height:1.8;margin-top:3px}}
.quote h3{{color:#006454}}mark{{background:#ffe18c;color:inherit;border-radius:4px;padding:0 3px;font-weight:bold}}
.heading{{margin:12px 0 8px}}.heading b{{margin-left:auto;font-size:.92rem}}
.flag{{font-size:.83rem;font-weight:600;background:#dcf3ec;color:#126053;padding:2px 8px;border-radius:6px}}
[data-check="1"] .flag{{background:#fff0d5;color:#884104}}
.rater{{background:#f1f6f7;border-radius:10px;padding:13px 16px}}
h4{{gap:8px;margin-bottom:8px}}h4 strong{{color:#006454}}h4 span{{margin-left:auto;font-size:.88rem;font-weight:500}}
.rater p{{font-size:.94rem;margin-top:5px}}.tag{{display:inline-block;margin:0 8px;padding:0 5px;font-size:.8rem;
border:1px solid #bdcfd1;background:white;border-radius:4px}}
.model{{margin:16px 0 8px}}dl{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}}
dl div{{padding-top:6px;border-top:2px solid #b7cecc}}dd{{font-size:1.23rem;font-weight:700}}
footer{{padding:12px 0}}#empty{{text-align:center;padding:28px}}
@media(max-width:940px){{.hero{{padding:20px}}.stats{{gap:14px}}.filters{{gap:6px}}
.stats strong{{font-size:1.38rem}}select,button{{padding:6px 8px}}}}
@media(max-width:760px){{main{{margin:12px auto}}.two{{grid-template-columns:1fr;gap:8px}}
article{{padding:16px}}.hero{{gap:12px}}.quote{{padding:8px 0 0}}.quote p{{font-size:1.02rem}}
header>div:first-child{{flex-basis:100%}}dl{{grid-template-columns:repeat(2,1fr)}}#agenda{{flex-basis:100%}}
.filters select:not(#agenda){{flex:1 1 44%;min-width:0}}.filters button{{flex:auto}}
.stats{{gap:12px}}.stats div{{font-size:.82rem}}.rater{{padding:11px}}}}
@media print{{nav,.pager{{display:none}}article{{break-inside:avoid}}.hero,.hero p,.stats div,.stats strong,.stats div:last-child strong{{color:#17343b}}}}
</style>
<main>
 <section class="hero">
  <div><h1>‘책임’은 같은 뜻으로 쓰였을까?</h1><p>2017·2022년 정권 교체 전후 국회 발언 {count}쌍</p></div>
  <div class="stats" aria-label="전체 표본 요약">
   <div>두 AI 모두 동일 안건 판정<strong>{same} / {count}쌍</strong></div>
   <div>의미 점수 불일치·유보<strong>{check}쌍</strong></div>
  </div>
 </section>
 <section class="intro">
  <p><b>같은 AI 모델로 두 번 평가했습니다.</b> 사람 평가는 포함하지 않습니다. 같은 발언 문맥이 여러 쌍에 쓰일 수 있습니다.</p>
  {overview}
  <p>네 모델의 코사인 유사도는 각 모델이 표현한 문맥의 유사성입니다. 뜻이 같은지를 직접 측정한 점수로 해석하기 어렵습니다.</p>
  <details><summary>뜻과 입장, 안건 구분 및 수치 읽는 법</summary>
   <p>뜻 유사도는 1 전혀 다른 뜻, 2 약간 관련, 3 매우 유사, 4 같은 뜻입니다. 0은 판단 불가입니다. 두 점수가 다르거나 한쪽이라도 0이면 불일치·유보에 포함됩니다.</p>
   <p>발언을 가린 부분은 〔가림〕으로 표시합니다. AI별 A와 B 옆의 작은 상자는 발언자의 입장이고, 이어지는 문구는 ‘책임’의 뜻을 판단한 근거입니다. 예를 들어 잘못을 인정하거나 부인하는 두 사람이 같은 뜻으로 ‘책임’을 쓸 수 있습니다.</p>
   <p>법안 토론, 동일 사건 후보, 제도명은 쌍을 구성한 기준입니다. 두 AI가 모두 동일 안건으로 판단한 쌍은 필터로 따로 볼 수 있습니다.</p>
   <p>형태소와 글자 TF-IDF는 공통 어휘와 글자 조각을, KLUE 모델은 문맥을 벡터로 표현합니다. 모델별 점수 범위가 달라 절댓값만으로 성능 순위를 매길 수 없습니다. — 표시는 값이 없는 경우입니다.</p>
  </details>
 </section>
 <nav aria-label="발언 쌍 필터">
  <div class="filters">
   <button data-mode="all" aria-pressed="true">전체</button>
   <button data-mode="same" aria-pressed="false">두 AI 모두 동일 안건</button>
   <button data-mode="check" aria-pressed="false">의미 불일치·유보</button>
   <span role="status" id="counter">{count} / {count}쌍</span>
   <button id="focus" aria-pressed="false">한 쌍씩 보기</button>
  </div>
  <div class="filters">
   <select id="agenda" aria-label="안건명"><option value="">모든 안건명</option>{options}</select>
   <select id="kind" aria-label="안건 유형"><option value="">모든 유형</option><option value="bill">단일 법안 토론</option><option value="issue">동일 사건 후보</option><option value="fixed">제도명</option></select>
   <select id="year" aria-label="정권 교체 연도"><option value="">모든 연도</option><option value="2017">2017년</option><option value="2022">2022년</option></select>
   <select id="period" aria-label="교체 시기"><option value="">교체 전후</option><option value="pre">교체 전</option><option value="post">교체 후</option></select>
   <select id="relation" aria-label="진영 관계"><option value="">진영 조합</option><option value="within">같은 진영</option><option value="between">다른 진영</option></select>
  </div>
 </nav>
 <div id="pager" class="pager" hidden>
  <button id="prev">← 이전</button><strong id="index" aria-live="polite"></strong><button id="next">다음 →</button>
 </div>
 <p id="empty" hidden>조건에 맞는 쌍이 없습니다. 전체를 선택하면 필터가 초기화됩니다.</p>
 {cards}
 <footer>발언 출처 · 국회사무처 국회회의록시스템</footer>
</main>
<script>
const el=id=>document.getElementById(id);
const cards=[...document.querySelectorAll('article')], selectors=[...document.querySelectorAll('select')];
const buttons=document.querySelectorAll('button[data-mode]');
let mode='all', single=false, index=0, active=[];
function show(){{
  for(const card of cards)card.hidden=single ? card!==active[index] : !active.includes(card);
  el('empty').hidden=active.length>0;
  el('counter').textContent=active.length+' / '+cards.length+'쌍';
  el('pager').hidden=!single || !active.length;
  el('index').textContent=active.length ? (index+1)+' / '+active.length+'쌍' : '';
  el('prev').disabled=index===0;
  el('next').disabled=index+1>=active.length;
}}
function apply(){{
  index=0;
  active=cards.filter(c=>(mode==='all' || c.dataset[mode]==='1') &&
    selectors.every(s=>!s.value || c.dataset[s.id]===s.value));
  show();
}}
buttons.forEach(b=>b.onclick=()=>{{
  mode=b.dataset.mode;
  if(mode==='all')selectors.forEach(s=>s.value='');
  buttons.forEach(other=>other.setAttribute('aria-pressed',String(b===other)));
  apply();
}});
selectors.forEach(s=>s.onchange=apply);
el('focus').onclick=()=>{{
  single=!single;
  el('focus').setAttribute('aria-pressed',String(single));
  el('focus').textContent=single?'목록으로 보기':'한 쌍씩 보기';
  show();
}};
function go(delta){{
  if(!single || index+delta<0 || index+delta>=active.length)return;
  index+=delta;show();
  el('pager').scrollIntoView({{block:'nearest'}});
}}
el('prev').onclick=()=>go(-1);
el('next').onclick=()=>go(1);
document.addEventListener('keydown',e=>{{
  if(!single || e.target.tagName==='SELECT' || e.altKey || e.metaKey || e.ctrlKey)return;
  if(e.key==='ArrowLeft' || e.key==='ArrowRight'){{e.preventDefault();go(e.key==='ArrowLeft'?-1:1)}}
}});
apply();
</script>
</html>
"""
