"""Build a standalone Korean report from the three published responsibility summaries."""
from __future__ import annotations

from html import escape
import json
from math import isclose, isfinite
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results" / "full_responsibility"
YEARS = ("2017", "2022")
SCOPES = {"all": "전체 회의", "outside_pilot": "예비 회의 제외"}
PARTS = {"pre_unseen": "교체 전", "post_unseen": "교체 후"}
MATCH = "matched_target_minus_matched_control"


def _count(n):
    if type(n) is not int or n < 0:
        raise ValueError("Invalid count")
    return f"{n:,}"


def _num(x, signed=False):
    if type(x) not in (float, int) or not isfinite(x) or not (-1 if signed else 0) <= x <= 1:
        raise ValueError("Invalid AUC or difference")
    return (f"{x:+.3f}" if signed and x else f"{x:.3f}").replace("-", "−")


def _ci(pair, signed=False):
    if pair is None:
        return "구간 산출 불가"
    low, high = pair
    if low > high:
        raise ValueError("Reversed interval")
    return f"[{_num(low, signed)}, {_num(high, signed)}]"


def _value(score, ci, signed=False):
    return f"<b>{_num(score, signed)}</b><small>{_ci(ci, signed)}</small>"


def _line(pre, post, pre_ci=None, post_ci=None):
    """Coordinates are percentages of the complete AUC scale, with fixed-size markers."""
    parts = ['<svg class="track" width="100%" height="40" aria-hidden="true">']
    for x in (0, 25, 50, 75, 100):
        parts.append(f'<line x1="{x}%" x2="{x}%" y2="40" stroke="{"#829b94" if x==50 else "#dce6e0"}" stroke-dasharray="3 3"/>')
    parts.append(f'<line x1="{100*pre}%" x2="{100*post}%" y1="12" y2="28" stroke="#9bafa9" stroke-width="2"/>')
    for x, ci, y, color, shape in (
        (pre, pre_ci, 12, "#006858", '<circle r="5.5"/>'),
        (post, post_ci, 28, "#b74418", '<path d="M0 -7 L7 0 0 7 -7 0 Z"/>'),
    ):
        if ci:
            lo, hi = ci
            parts.append(f'<line x1="{100*lo}%" x2="{100*hi}%" y1="{y}" y2="{y}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>')
        parts.append(f'<svg x="{100*x}%" y="{y}" width="1" height="1" overflow="visible" fill="{color}" stroke="white" stroke-width="1.3">{shape}</svg>')
    return "".join(parts) + '<g class="markers" font-size="11" fill="#49665e"><text y="52">0</text><text x="50%" y="52" text-anchor="middle">0.5</text><text x="100%" y="52" text-anchor="end">1</text></g></svg>'


def _panel(data, paired):
    panel = "repeat" if paired else "all"
    heading = "동일 의원" if paired else "전체 의원"
    note = ("전후에 모두 ‘책임’을 쓴 의원만 남겼습니다. 같은 의원을 전후에 함께 다시 뽑아 <strong>차이의 95% 구간</strong>을 구했습니다."
            if paired else "각 시점에 ‘책임’을 쓴 의원을 모두 비교했습니다. <strong>95% 구간은 교체 전과 후의 AUC 각각</strong>에 해당합니다.")
    rows = [f"""<article id="{panel}" data-group="{panel}">
        <h3>{heading}</h3><p>{note}</p>
        <div class="compare axis" aria-hidden="true"><span>연도와 회의 범위</span>
        <span class="ticks"><span>0</span><span>0.25</span><span>0.5</span><span>0.75</span><span>1</span></span>
        <span class="before">● 교체 전</span><span class="after">◆ 교체 후</span><span>차이 (후 − 전)</span></div>"""]
    for year in YEARS:
        for scope, name in SCOPES.items():
            item = data["years"][year][scope]
            if paired:
                pre, post, delta = item["pre"], item["post"], item["post_minus_pre"]
                if not isclose(post - pre, delta, abs_tol=1e-10):
                    raise ValueError("Inconsistent paired difference")
                n = _count(item["speakers"]) + "명"
                a, b, diff = _num(pre), _num(post), _value(delta, item["ci95"], True)
                line = _line(pre, post)
            else:
                left, right = (item["models"]["logit"][k] for k in PARTS)
                n = f'전 {_count(left["speakers"])}명 · 후 {_count(right["speakers"])}명'
                pre, post = left["auc"], right["auc"]
                a, b = (_value(d["auc"], d["ci95"]) for d in (left, right))
                diff = _num(post-pre, True)
                line = _line(pre, post, left["ci95"], right["ci95"])
            rows.append(f"""<div class="compare result" data-year="{year}" data-sample="{scope}">
              <div class="sample"><strong>{year}</strong> {name}<small>{n}</small></div>
              {line}
              <div class="before"><span class="key">● 교체 전</span>{a}</div>
              <div class="after"><span class="key">◆ 교체 후</span>{b}</div>
              <div class="change"><span class="key">후 − 전</span>{diff}</div>
            </div>""")
    return "".join(rows) + "</article>"


def _matched(data, within=False):
    rows = []
    for year in YEARS:
        for scope, name in SCOPES.items():
            cell = data["years"][year][scope]
            for part, period in PARTS.items():
                raw, target, control = (cell["models"][k][part]
                                        for k in ("logit", "matched_target", "matched_control"))
                if any(target[k] != control[k] for k in ("speeches", "speakers", "meetings_both_camps")):
                    raise ValueError("Different populations in matched comparison")
                if within:
                    def meeting(d):
                        auc = d["within_meeting_auc"]
                        score = "—" if auc is None else _num(auc)
                        return f'{score}<small>{_count(d["meetings_both_camps"])}개 회의</small>'
                    values = "".join(f"<td>{meeting(d)}</td>" for d in (raw, target, control))
                else:
                    delta = cell["contrasts"][MATCH][part]
                    if not isclose(delta["auc_delta"], target["auc"] - control["auc"], abs_tol=1e-10):
                        raise ValueError("Inconsistent matched difference")
                    values = (f'<td>{_num(raw["auc"])}<small>{_count(raw["speeches"])}건</small></td>'
                              f'<td>{_count(target["speeches"])}쌍</td>'
                              f'<td>{_num(target["auc"])}</td><td>{_num(control["auc"])}</td>'
                              f'<td>{_value(delta["auc_delta"], delta["ci95"], True)}</td>')
                rows.append(f'<tr data-sample="{scope}"><th scope="row">{year} {period}<small>{name}</small></th>{values}</tr>')
    columns = (["시기", "원표본", "짝지은 ‘책임’", "대조 발언"] if within else
               ["시기", "원표본", "발언 쌍", "짝지은 ‘책임’", "대조 발언", "차이와 95% 구간"])
    title = "회의별 AUC의 평균" if within else "같은 회의에서 짝지은 발언의 의원별 AUC"
    heads = "".join(f'<th scope="col">{h}</th>' for h in columns)
    return (f'<div class="scroll" role="region" tabindex="0" aria-label="{title}"><table aria-label="{title}">'
            f'<thead><tr>{heads}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def _bills(data):
    total, fresh = (data[k]["total"] for k in ("all", "new"))
    rows = []
    for key, title in (("all", "전체 발언"), ("new", "기존 검토 발언 제외")):
        counts = data[key]["total"]
        cells = {(str(d["year"]), d["period"]): d["pairs"] for d in data[key]["by_cell"]}
        if len(cells) != 4 or sum(cells.values()) != counts["pairs"]:
            raise ValueError("Inconsistent bill pair counts")
        cols = "".join(f"<td>{_count(cells[y,p])}</td>" for y in YEARS for p in ("pre", "post"))
        rows.append(f'<tr><th scope="row">{title}</th>{cols}<td><b>{_count(counts["pairs"])}쌍</b></td></tr>')
    return f"""<section id="bills">
      <div class="eyebrow">03　단독 법안 대조</div>
      <h2>같은 법안을 논의한 두 진영의 발언은 몇 쌍일까?</h2>
      <p>한 법안만 다룬 구간으로 연결된 발언은 {_count(total["speeches"])}건입니다. 같은 회의에서 같은 법안을 놓고 두 진영이 모두 ‘책임’을 쓴 경우는
      <strong>{_count(total["both_camps"])}개 회의·법안 조합에서 {_count(total["pairs"])}쌍</strong>이었습니다.
      이전에 검토한 발언을 빼고 다시 짝지으면 <strong>{_count(fresh["pairs"])}쌍</strong>이 남습니다.</p>
      <div class="scroll" tabindex="0" role="region" aria-label="단독 법안 비교">
       <table aria-label="같은 회의와 법안에서 짝지은 발언 수">
       <thead><tr><th scope="col">발언 범위</th><th scope="col">2017 전</th><th scope="col">2017 후</th>
       <th scope="col">2022 전</th><th scope="col">2022 후</th><th scope="col">합계</th></tr></thead>
       <tbody>{"".join(rows)}</tbody></table>
      </div>
      <p>회의·법안 조합마다 의원당 첫 발언을 한 번만 썼습니다. 두 행에는 같은 발언이 들어갈 수 있어 합산할 수 없습니다. 표본이 작아 같은 법안에서 ‘책임’의 뜻이 진영별로 다른지 판단하기 어렵습니다.</p>
    </section>"""


def build_page(transfer, repeat, bills):
    """Embed only formatted aggregate counts and scores, without any raw input text."""
    if not transfer["contexts_sha256"] or transfer["contexts_sha256"] != repeat["contexts_sha256"]:
        raise ValueError("Context sources differ")
    full = [transfer["years"][y]["all"] for y in YEARS]
    n = sum(d["speeches"] for d in full)
    if n != bills["audit"]["source_speeches"]:
        raise ValueError("Bill audit covers a different number of speeches")
    drops = [repeat["years"][y][s]["post_minus_pre"] for y in YEARS for s in SCOPES]
    trend = ("두 해 모두 교체 전의 발언으로 학습한 모형이 교체 후에는 의원의 진영을 잘 구분하지 못했습니다. "
             "예비 조사 회의를 빼고 전후에 모두 발언한 의원만 봐도 같은 흐름이 나타났습니다."
             if max(drops) < 0 and all(d["models"]["logit"]["post_unseen"]["auc"] <
                                      d["models"]["logit"]["pre_unseen"]["auc"] for d in full)
             else "각 해의 교체 전 발언으로 학습한 규칙을 전후 두 시기에 적용해 구분력을 비교했습니다.")
    terms = "·".join(transfer["excluded_control_terms"])
    return _HEAD + f"""
    <div class="mast"><strong>HI-ASSEMBLY</strong><span>대한민국 국회 회의록 연구</span></div>
    <header><div class="eyebrow">2017　/　2022　　정권 교체 전후 각 1년</div>
      <h1>‘책임’ 주변의 말로 진영을 구분할 수 있을까?</h1>
      <p>{trend}</p>
      <div class="totals">두 시기 합계　<strong>{_count(sum(d["meetings"] for d in full))}개 회의</strong>　·　
      <strong>발언 {_count(n)}건</strong>　·　‘책임’ <strong>{_count(sum(d["mentions"] for d in full))}회</strong></div>
    </header>
    <section id="transfer">
      <div class="eyebrow">01　정권 교체와 진영 구분력</div>
      <h2>교체 전과 후, 두 진영을 얼마나 잘 구분했을까?</h2>
      <p>두 진영에서 의원을 한 명씩 뽑았을 때 모델이 보수 계열 의원에게 더 높은 점수를 줄 확률을 AUC로 표시했습니다. 동점은 절반으로 셉니다. <strong>0.500은 무작위 수준</strong>이고 1에 가까울수록 구분이 잘됩니다.</p>
      <nav aria-label="비교 범위">
       <div role="group" aria-label="회의 범위"><span>회의 범위</span>
        <button data-scope="both" aria-pressed="true">둘 다</button><button data-scope="all" aria-pressed="false">전체 회의</button><button data-scope="outside_pilot" aria-pressed="false">예비 회의 제외</button>
       </div>
       <div role="group" aria-label="의원 범위"><span>의원 범위</span>
        <button data-panel="both" aria-pressed="true">둘 다</button><button data-panel="all" aria-pressed="false">전체 의원</button><button data-panel="repeat" aria-pressed="false">동일 의원</button>
       </div>
      </nav>
      <p class="note">회의 선택은 아래 발언 대조에도 적용됩니다. 의원 선택은 이 절에만 적용됩니다.</p>
      {_panel(transfer, False)}
      {_panel(repeat, True)}
      <aside>교체 후 AUC가 0.500보다 조금 낮아도 ‘책임’의 의미가 반대로 바뀌었다고 볼 근거는 부족합니다. 발언 주제, 여야 역할, 시기별 어휘가 함께 바뀔 수 있어 정권 교체의 인과 효과도 분리할 수 없습니다.</aside>
    </section>
    <section id="matched">
      <div class="eyebrow">02　같은 회의의 다른 발언과 대조</div>
      <h2>‘책임’이 없는 발언에서도 구분할 수 있을까?</h2>
      <p>같은 회의에서 같은 의원이 한 다른 발언을 대조군으로 골랐습니다. {escape(terms)} 중 하나라도 나온 발언은 대조군에서 제외했습니다. 길이가 비슷한 발언을 짝짓고 같은 수의 주변 단어를 썼습니다. 이 비교에서는 시점별로 전체 의원을 봅니다.</p>
      <p>원표본은 ‘책임’이 나온 모든 발언입니다. <strong>차이는 짝지은 ‘책임’ 발언의 AUC에서 대조 발언의 AUC를 뺀 값</strong>입니다. 구간이 0을 포함하면 두 발언 유형의 구분력이 다르다고 판단하기 어렵습니다.</p>
      {_matched(transfer)}
      <details><summary>같은 회의 안에서만 구분력을 계산하면?</summary>
       <p>양쪽 진영 의원이 모두 있는 회의마다 AUC를 계산한 뒤 회의별로 같은 비중을 두고 평균했습니다. 위 표의 의원별 AUC와 계산 단위가 다릅니다.</p>
       {_matched(transfer, True)}
      </details>
    </section>
    {_bills(bills)}
    <section class="method">
      <h2>분석 방법과 자료 범위</h2>
      <ul>
       <li>2017년과 2022년 각각 5월 10일을 기준으로 전년 5월 10일부터 이듬해 5월 9일까지 비교했습니다. 수집 대상 전체에서 확보하지 못한 회의는 {_count(bills["unavailable_meetings"])}개입니다.</li>
       <li>전체 회의에는 예비 조사 자료가 포함됩니다. 예비 회의 제외 조건에서는 예비 조사 회의 목록({_count(transfer["pilot_meetings"])}개)과 겹치는 회의를 빼고 다시 학습하고 평가했습니다.</li>
       <li>발언마다 처음 나온 ‘책임’의 앞뒤 최대 12개씩의 토큰으로 TF-IDF 로지스틱 회귀 모형을 학습했습니다. 각 의원에게는 본인의 발언을 학습에서 뺀 모형을 적용했습니다. 발언 점수는 의원별로 평균했습니다.</li>
       <li>학습한 모형을 고정하고 두 진영 안에서 의원을 복원 추출했습니다. 전체 의원은 {_count(transfer["bootstrap"])}회, 동일 의원은 {_count(repeat["bootstrap"])}회 반복해 2.5%와 97.5% 지점을 구했습니다. 동일 의원은 전체 모형의 평가 대상만 제한했습니다.</li>
      </ul>
    </section>
    <footer>Hi-Assembly　/　국회 회의록 ‘책임’ 문맥 연구</footer>
    </main>""" + _JS


def render(folder=OUT):
    folder = Path(folder)
    inputs = [json.loads((folder / f"{key}.json").read_text(encoding="utf-8-sig"))
              for key in ("transfer", "repeat_speakers", "bill_pairs")]
    page = build_page(*inputs)
    result = folder / "report.html"
    result.write_text(page, encoding="utf-8")
    return result


_HEAD = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>‘책임’ 주변의 말로 진영을 구분할 수 있을까? · 국회 회의록</title>
<style>
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;background:#f6f6ef;color:#142e2c;font:16px/1.65 'Malgun Gothic','Apple SD Gothic Neo',sans-serif;word-break:keep-all;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:auto;padding:20px 24px 50px}
.mast,.totals,.eyebrow,.note,footer{font-size:13px}
.mast{display:flex;justify-content:space-between;margin:0 3px 16px;color:#385b53}
.mast strong,.eyebrow{letter-spacing:.09em}
header{background:#073f3b;color:#fff;padding:28px 36px;border-radius:15px;border-left:6px solid #d69849}
header .eyebrow{color:#f0d6a0}header p{font-size:18px;color:#e1efea;max-width:820px}
.eyebrow{font-weight:bold;color:#006958}
.totals{padding-top:13px;margin-top:19px;border-top:1px solid #47746d;color:#d7e6e2}
.totals strong{font-size:16px;color:white;white-space:nowrap}
h1,h2,h3{line-height:1.4;letter-spacing:-.04em;margin:6px 0 8px}
h1{font-size:clamp(25px,3.6vw,39px)}
h2{font-size:clamp(20px,3.1vw,26px)}
h3{font-size:20px;margin:0 0 3px;color:#005c4c}
p{margin:7px 0 0}section{margin-top:20px;border:1px solid #d8dfd8;background:#fffefa;padding:26px 30px;border-radius:14px}
section p,.method li{color:#36534d;font-size:15px}
strong{color:inherit}section strong{color:#143e35}
nav,nav div{display:flex;align-items:center;flex-wrap:wrap}
nav{gap:12px 24px;margin-top:18px;justify-content:space-between}
nav div{gap:5px}nav span,button,summary{font:inherit;font-size:14px}
nav span{margin-right:5px;font-weight:bold}
button{border:1px solid #b8c9c3;background:#fffefa;color:#1a413c;padding:5px 11px;border-radius:7px;cursor:pointer}
button[aria-pressed=true]{background:#07584e;color:white;border-color:#07584e}
button:hover{border-color:#07584e}
:focus-visible{outline:3px solid #d6922c;outline-offset:2px}
.note{color:#536c65}
article{margin:22px 0 0;padding-top:15px;border-top:1px solid #d1ded9}
article p{margin:0 0 12px;font-size:14px}
.compare{display:grid;grid-template-columns:168px minmax(130px,1fr) repeat(3,154px);gap:8px;align-items:center;padding:8px 10px}
.compare>div:nth-last-child(-n+3),.axis>span:nth-last-child(-n+3){text-align:center}
.compare:nth-child(2n+1){background:#f0f5f0}
.axis{font-size:13px;color:#3f5d55;font-weight:bold}
.ticks{display:flex;justify-content:space-between;font-size:12px;font-weight:400}
.track{display:block;overflow:visible}.markers{display:none}
.result{font-size:19px;font-weight:bold;border-bottom:1px solid #e6ebe5}
.before{color:#006858}.after{color:#a13b19}.key{display:none}
small{display:block;font-weight:400;color:#4a655e;font-size:12px;white-space:nowrap}
.sample{font-size:14px;font-weight:400}.sample strong{margin-right:5px;font-size:16px}
aside{margin-top:20px;padding:14px 17px;background:#f6f1e3;color:#554229;border-radius:8px;border-left:3px solid #bc8940;font-size:15px}
.scroll{overflow:auto;margin-top:16px}.scroll:focus-visible{outline-offset:-3px}
table{background:white;border-collapse:collapse;white-space:nowrap;width:100%;text-align:right;font-size:15px}
td,th{border-bottom:1px solid #dde6df;padding:9px 13px}
thead th{background:#e9f0eb;font-size:14px;color:#36554e}
th:first-child{text-align:left;position:sticky;left:0}tbody th{background:#fff}
tbody tr:nth-child(4n+3),tbody tr:nth-child(4n+4),tbody tr:nth-child(4n+3) th,tbody tr:nth-child(4n+4) th{background:#f6f9f5}
tbody td:last-child{color:#004c43}
details{margin-top:18px}summary{color:#056555;font-weight:bold;cursor:pointer}
ul{margin:8px 0 0;padding-left:20px}li+li{margin-top:5px}
footer{margin-top:15px;color:#536c65}
@media(max-width:960px){
 .compare{grid-template-columns:146px minmax(114px,1fr) repeat(3,140px);gap:5px;padding-inline:4px}
 section{padding:22px 18px}
}
@media(max-width:820px){
 .compare{grid-template-columns:repeat(3,minmax(0,1fr));padding:10px}
 .sample{grid-column:1/-1;display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap}
 .sample strong{margin:0}.sample small{margin-left:auto}.track{grid-column:1/-1;width:98%;margin:auto}
 .axis{display:none}.key{display:block;font-size:13px}.markers{display:block}.track{height:55px}
 .result{border-top:1px solid #dbe5df}
 .result .track{background:linear-gradient(90deg,transparent 49.9%,#e9eeea 49.9% 50.1%,transparent 50.1%)}
 .scroll:after{content:"표가 잘리면 좌우로 밀어 보세요.";display:block;color:#536c65;font-size:12px;padding:5px 0}
 th,td{padding:7px 10px;font-size:14px}
}
@media(max-width:560px){
 main{padding:14px 10px 32px}header,section{padding:18px 14px}header p{font-size:16px}
 .mast,.eyebrow,.note,footer{font-size:12px}nav span,button{font-size:13px}button{padding:6px 8px}
 .compare{padding:10px 4px;gap:5px 2px}
 .result{font-size:17px}.result small{white-space:normal;font-size:11px;word-break:normal;overflow-wrap:normal}
 .sample small{font-size:12px}
 .method li,section p,aside{font-size:14px}
}
@media print{
 body{background:white}main{padding:0}*{print-color-adjust:exact}
 article,aside,table,header{break-inside:avoid}nav,.note,.scroll:after{display:none}
 .scroll{overflow:visible}th,td{font-size:12px;padding:5px}th:first-child{position:static}
}
</style></head><body><main>
"""


_JS = """<script>
'use strict';
function filterRows(key,group) {
 const choices=document.querySelectorAll('[data-'+key+']');
 const rows=document.querySelectorAll('[data-'+group+']');
 for (const choice of choices) {
  choice.onclick=()=>{
   const current=choice.dataset[key];
   for(const other of choices)other.setAttribute('aria-pressed',String(choice===other));
   for(const row of rows)row.hidden=current!=='both'&&row.dataset[group]!==current;
  };
 }
}
filterRows('scope','sample');
filterRows('panel','group');
</script></body></html>"""


if __name__ == "__main__":
    print(render())
