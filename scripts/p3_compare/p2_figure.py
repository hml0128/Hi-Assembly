"""Create the Korean presentation figure for the 2017 comparison from aggregate data."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

RESULTS = Path(__file__).resolve().parents[2] / "results/p2_f1"
INK, MUTED, TEAL, RUST = "#142f35", "#475e64", "#006959", "#b2481e"


def figure(path=RESULTS):
    report = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    with (path / "speaker_overlap.csv").open(encoding="utf-8-sig") as f:
        overlap = {r["term"]: r for r in csv.DictReader(f)}
    rows = [r for r in report["rows"] if r["variant"] == "main"
            and r["post_accuracy"] is not None and r["group"] not in {"control", "random"}]
    if report["flip"] != "F1" or not rows:
        raise ValueError("Requires F1 results")
    for row in rows:
        pair = overlap[row["term"]]
        if int(pair["n_returning"]) + int(pair["n_new"]) != row["n_post"]:
            raise ValueError("Inconsistent comparison files")
    stat = next(t for t in report["tests"] if t["variant"] == "main" and t["subset"] == "analysis")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Noto Sans KR", "Malgun Gothic", "Apple SD Gothic Neo",
                               "Noto Sans CJK KR", "NanumGothic") if f in fonts), None)
    if family is None:
        raise RuntimeError("Install Noto Sans KR to render Korean text")
    with rc_context({"font.family": family, "text.parse_math": False}):
        fig = Figure(figsize=(14.4, 10), dpi=150, facecolor="#fffefa")
        FigureCanvasAgg(fig)

        def label(x, y, text, size=12, color=INK, weight="normal", ha="left"):
            fig.text(x, y, text, fontsize=size, color=color, weight=weight, ha=ha, va="center")

        label(.037, .956, "HI-ASSEMBLY    /    2017년 정권 교체    /    P2 비교", 12, TEAL, "bold")
        label(.037, .9, "정권 교체 뒤에도 발언의 진영을 맞힐 수 있을까?", 25, INK, "bold")
        label(.038, .847, f"교체 후 정확도가 50% 미만인 단어는 지위어 {stat['status_pass']}개 중 "
              f"{stat['status_below']}개, 정체성어 {stat['identity_pass']}개 중 {stat['identity_below']}개였다.  "
              f"양측 Fisher 검정 p = {stat['p']:.3f}", 14, INK)
        label(.16, .778, "기본 분석   |   정권 교체 전후", 15, TEAL, "bold")
        label(.575, .778, "추가 분석   |   평가 의원의 과거 발언", 15, TEAL, "bold")
        for x, left, right in ((.16, "교체 전", "교체 후"), (.575, "학습에서 제외", "학습에 포함")):
            label(x, .736, "○  " + left, 12, RUST, "bold")
            label(x + .161, .736, "●  " + right, 12, TEAL, "bold")

        y0, height = .128, .535
        n = len(rows)
        pos = lambda i: y0 + height * (1 - (i+.5) / n)
        fig.add_artist(Rectangle((.031, pos(stat["status_pass"]-1)-height/(2*n)), .94,
                                 height*stat["status_pass"]/n, color="#eff5ed", lw=0, zorder=-1))
        label(.039, pos(0), "지위어", 11, TEAL, "bold")
        label(.039, pos(stat["status_pass"]), "정체성어", 11, TEAL, "bold")
        for i, r in enumerate(rows):
            label(.144, pos(i), r["term"], 12, INK, "bold", "right")
        for x, keys, values in ((.16, ("pre_accuracy", "post_accuracy"), rows),
                                (.575, ("excluded_accuracy", "known_accuracy"), [overlap[r["term"]] for r in rows])):
            ax = fig.add_axes([x, y0, .292, height])
            ax.set_axis_off()
            ax.set(xlim=(39, 71), ylim=(n-.5, -.5))
            for tick in (40, 50, 60, 70):
                ax.axvline(tick, color="#839491" if tick == 50 else "#dce4e0",
                           lw=1, ls="--" if tick == 50 else "-")
                label(x+.292*(tick-39)/32, .689, str(tick)+"%", 10.5, MUTED, ha="center")
            label(x+.354, .689, "정확도 (%)", 10.5, MUTED, ha="center")
            for i, row in enumerate(values):
                a, b = [100*float(row[k]) for k in keys]
                if not 39 <= min(a,b) <= max(a,b) <= 71:
                    raise ValueError("Adjust axis range for new results")
                ax.plot([a,b], [i,i], color="#93aba8", lw=2.1, zorder=2)
                ax.scatter(a, i, s=54, facecolor="#fffefa", edgecolor=RUST, linewidth=1.7, zorder=3)
                ax.scatter(b, i, s=44, color=TEAL, edgecolor="white", linewidth=.6, zorder=4)
                label(x+.328, pos(i), f"{a:.1f}", 11, RUST, ha="center")
                label(x+.379, pos(i), f"{b:.1f}", 11, TEAL, "bold", "center")
        label(.037, .086, "왼쪽은 교체 전 의원별 교차검증 정확도가 55% 이상인 단어만 비교했다. 점선은 50% 기준이다.", 11.5, MUTED)
        label(.037, .05, "오른쪽은 같은 단어를 전후 모두 쓴 의원의 교체 후 용례만 비교했다. 학습에 포함한 네 모델의 평균과 제외한 한 모델의 정확도다.", 11.5, MUTED)
        fig.savefig(path / "comparison.png", metadata={"Software": "Hi-Assembly"})


if __name__ == "__main__":
    figure()
