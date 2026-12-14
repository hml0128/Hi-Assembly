"""Reproduce the exploratory AI review on the 2017 책임 sample.

The saved blind ratings stay unchanged. Keep excerpts and source identifiers in
the ignored dataset folder. Write only de-identified results under results/.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare.score_review_pairs import score_pairs, _cosines  # noqa: E402
from assembly.compare_contexts import CAMPS, key, one_per_speech, period  # noqa: E402
from scripts.p3_compare.rate_pairs import RATINGS  # noqa: E402

DATA = ROOT / "dataset/pilot-2017"
OUT = ROOT / "results/context_pilot/responsibility_review"
COLUMNS = ("tfidf_cosine", "without_cues_cosine", "margin_gap")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(items):
    result = {}
    for item in items:
        pid = item["pair_id"]
        if not re.fullmatch(r"P\d{5}", pid) or pid in result:
            raise ValueError("Missing or duplicate pair identifier")
        result[pid] = item
    return result


def validate_rating(r):
    stances = {"찬성", "반대", "혼합", "중립", "불명"}
    if (set(r) != {"pair_id", *RATINGS}
            or r["meaning_0_4"] not in {"0", "1", "2", "3", "4"}
            or r["same_topic"] not in {"동일 안건", "같은 분야 다른 안건", "다른 분야", "불명"}
            or any(r[f"stance_{s}"] not in stances
                   or not (r[f"criterion_{s}"] or "").strip() for s in "AB")):
        raise ValueError(f'Incomplete or invalid assessment for {r["pair_id"]}')


def join(pairs, keys, reviewers, models):
    texts, sources, a, b = map(index, [pairs, keys, *reviewers])
    if not texts or not all(texts.keys() == x.keys() for x in (sources, a, b, models)):
        raise ValueError("The reviewed pair sets do not match")
    joined = []
    for pid, pair in texts.items():
        key = sources[pid]
        for r in a[pid], b[pid]:
            validate_rating(r)
        relation = "within" if key["camp_A"] == key["camp_B"] else "between"
        if (key["relation"] != relation or key["conf_A"] != key["conf_B"]
                or key["speaker_A"] == key["speaker_B"]
                or any(pair["text_"+side].count("【책임】") != 1
                       or key["period"] != ("pre" if key["date_"+side] < "2017-05-10" else "post")
                       for side in "AB")):
            raise ValueError(f"{pid} is not a validated same-meeting pair")
        x, y = int(a[pid]["meaning_0_4"]), int(b[pid]["meaning_0_4"])
        joined.append(dict(pair_id=pid, text_A=pair["text_A"], text_B=pair["text_B"],
                           period=key["period"], relation=relation,
                           reviewer_a=a[pid], reviewer_b=b[pid],
                           mean_score=(x + y) / 2 if x and y else None,
                           **{k: models[pid][k] for k in COLUMNS}))
    return joined


def correlation(rows, feature):
    pairs = [(r["mean_score"], r[feature]) for r in rows
             if r["mean_score"] is not None and r[feature] is not None]

    def rho(values):
        if len(values) < 3:
            return None
        x, y = zip(*values)
        if len(set(x)) < 2 or len(set(y)) < 2:
            return None
        return float(spearmanr(x, y).statistic)

    loo = [rho(pairs[:i] + pairs[i+1:]) for i in range(len(pairs))]
    defined = [x for x in loo if x is not None]
    return dict(n=len(pairs), spearman=rho(pairs),
                leave_one_out=[min(defined), max(defined)] if defined else None,
                zero_scores=sum(s == 0 for _, s in pairs))


def summarize(rows):
    valid = [r for r in rows if r["mean_score"] is not None]
    x, y = ([int(r[reader]["meaning_0_4"]) for r in valid]
            for reader in ["reviewer_a", "reviewer_b"])
    both = [r for r in valid if r["reviewer_a"]["same_topic"] ==
            r["reviewer_b"]["same_topic"] == "동일 안건"]
    cells = {}
    for p in ("pre", "post"):
        cells[p] = {}
        for g in ("within", "between"):
            selected = [r for r in rows if r["period"] == p and r["relation"] == g]
            ratings = [r["mean_score"] for r in selected if r["mean_score"] is not None]
            cells[p][g] = dict(n=len(selected), usable=len(ratings),
                               mean=mean(ratings) if ratings else None)
    return {
        "source": "Two separate AI passes with the same model, no human labels",
        "total": len(rows), "usable": len(valid),
        "exact": sum(i == j for i, j in zip(x, y)),
        "within_one": sum(abs(i-j) <= 1 for i, j in zip(x, y)),
        "quadratic_kappa": float(cohen_kappa_score(x, y, labels=[1, 2, 3, 4], weights="quadratic"))
            if len(set(x+y)) > 1 else None,
        "topic_agreement": sum(r["reviewer_a"]["same_topic"] == r["reviewer_b"]["same_topic"]
                               for r in rows),
        "stance_agreement": sum(r["reviewer_a"][f] == r["reviewer_b"][f]
                                for r in rows for f in ("stance_A", "stance_B")),
        "same_agenda": [r["pair_id"] for r in both],
        "same_agenda_groups": dict(Counter(r["relation"] for r in both)),
        "cells": cells,
        "correlations": {f: correlation(valid, f) for f in COLUMNS},
    }


def token_check(contexts, keys, rows):
    """Post hoc diagnostic. Merge exactly one observed segmentation, refit
    pooled IDF for the local comparison only. Keep the main scores untouched.
    """
    pid = "P00014"
    original = next(r for r in rows if r["pair_id"] == pid)
    source = next(r for r in keys if r["pair_id"] == pid)
    lookup = [(source["conf_"+s], int(source["seq_"+s]), "책임") for s in "AB"]
    sample = one_per_speech(c for c in contexts if c["term"] == "책임"
                            and c["camp"] in CAMPS and period(c["date"], 2017))
    chosen = {key(r): r for r in sample}
    left, right = [chosen[k] for k in lookup]
    words = left["tokens"]
    i = next((j for j in range(len(words)-1) if words[j:j+2] == ["병원", "장"]), None)
    if (i is None or "병원장" not in right["tokens"]
            or not all("병원장" in original["text_"+s] for s in "AB")):
        raise ValueError("The observed token discrepancy is no longer present")
    edited = [dict(r, tokens=words[:i] + ["병원장"] + words[i+2:])
              if key(r) == lookup[0] else r for r in sample]
    new = _cosines(edited, {pid: lookup}, False)[pid]
    return {"pair_id": pid, "post_hoc": True, "scope": "merge 병원 + 장 in A only",
            "before": original["tfidf_cosine"], "after": new}


def load_review():
    local = DATA / "responsibility"
    paths = [local / "blind_pairs.csv", OUT / "ai_a.csv", OUT / "ai_b.csv"]
    log = (OUT / "protocol.md").read_text(encoding="utf-8")
    for path in paths:
        data = path.read_bytes()
        variants = (data, data.replace(b"\r\n", b"\n"),
                    data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        if not any(hashlib.sha256(v).hexdigest() in log for v in variants):
            raise ValueError(f"Review input differs from recorded version: {path.name}")
    pairs, a, b = map(read_rows, paths)
    keys = read_rows(local / "private_key.csv")
    with gzip.open(DATA / "contexts_screened.jsonl.gz", "rt", encoding="utf-8") as f:
        contexts = [json.loads(line) for line in f]
    rows = join(pairs, keys, [a, b], score_pairs(contexts, keys))
    return rows, token_check(contexts, keys, rows)


def main():
    from scripts.p3_compare.review_page import build_page
    rows, check = load_review()
    local = DATA / "responsibility"
    report = json.dumps({**summarize(rows), "token_check": check},
                        ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    (local / "reviewed.html").write_text(build_page(rows), encoding="utf-8")
    (OUT / "summary.json").write_text(report, encoding="utf-8")
    with (OUT / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        sheet = csv.writer(f)
        sheet.writerow(["pair_id", "period", "relation", "ai_a", "ai_b", "mean_score", *COLUMNS])
        for row in rows:
            sheet.writerow([row["pair_id"], row["period"], row["relation"],
                            row["reviewer_a"]["meaning_0_4"], row["reviewer_b"]["meaning_0_4"],
                            row["mean_score"], *(row[k] for k in COLUMNS)])
    print(report)


if __name__ == "__main__":
    main()
