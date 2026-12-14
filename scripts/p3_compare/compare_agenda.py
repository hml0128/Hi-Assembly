"""Compare the 37 blinded pairs and calculate descriptive meeting-level distances."""
from __future__ import annotations

import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare.agenda_data import WORK, OUT, read_csv, records
from scripts.p3_compare.analyze_review import correlation, index, validate_rating
from scripts.p3_compare.encode_agenda import clear_context, corpus
from scripts.p3_compare.agenda_page import build_page

MODELS = ("tfidf", "char", "base", "tuned")


def matrices(rows, digest):
    vectors = {}
    for tag in ("base", "tuned"):
        with np.load(WORK / f"{tag}.npz", allow_pickle=False) as m:
            if str(m["sample"]) != digest or list(m["ids"]) != [r["uid"] for r in rows]:
                raise ValueError("Re-encode changed samples")
            vectors[tag] = m["vectors"]
    lookup = {}
    for year in (2017, 2022):
        for c in records(ROOT / f"dataset/pilot-{year}/contexts_screened.jsonl.gz"):
            if c["term"] == "책임":
                lookup[f"{c['conf']}:{c['seq']}:{c['index']}"] = c["tokens"]
    tokens = [lookup[r["uid"]] for r in rows]
    vectors["tfidf"] = TfidfVectorizer(analyzer=lambda t: t).fit_transform(tokens).toarray()
    chars = [clear_context(r["text"])[0].replace("책임", " ") for r in rows]
    vectors["char"] = TfidfVectorizer(analyzer="char", ngram_range=(2, 4)).fit_transform(chars).toarray()
    for m in vectors.values():
        if not np.allclose(np.linalg.norm(m, axis=1), 1.0):
            raise ValueError("Undefined or non-unit input")
    return vectors


def group_metrics(items, array):
    """Equal weight for each member, then each of that member's occurrences."""
    avgs = {}
    for camp in ("democratic", "conservative"):
        speakers = sorted({r["speaker"] for r in items if r["camp"] == camp})
        if not speakers:
            return None
        avgs[camp] = np.stack([array[[i for i, r in enumerate(items)
                                      if r["speaker"] == s]].mean(axis=0) for s in speakers])
    d, c = avgs.values()
    x, y = d.mean(axis=0), c.mean(axis=0)
    xy = float(x @ y)
    length = np.linalg.norm(x) * np.linalg.norm(y)
    within = None
    if min(len(d), len(c)) >= 2:
        within = mean(mean(float(u @ v) for u, v in combinations(m, 2)) for m in (d, c))
    return {"PRT": float(1 - xy/length) if length else None,
            "APD": 1 - xy, "within_minus_between": None if within is None else within-xy}


def distances(groups, vectors, ids):
    result = []
    for g, data in sorted(groups.items()):
        indices = [ids[r["uid"]] for r in data]
        for k, array in vectors.items():
            d = group_metrics(data, array[indices])
            if d is not None:
                result.append(dict(group=g, type=data[0]["type"], title=data[0]["title"],
                                   year=data[0]["year"], period=data[0]["period"],
                                   mentions=len(data), speeches=len({r["seq"] for r in data}),
                                   speakers=len({r["speaker"] for r in data}), model=k, **d))
    return result


def bind(items, vectors, ids):
    paths = [WORK / "blind_pairs.csv", WORK / "pair_key.csv", OUT / "ai_a.csv", OUT / "ai_b.csv"]
    manifest = (OUT / "protocol.md").read_text(encoding="utf-8")
    for path in paths:
        original = path.read_bytes()
        raw = original.replace(b"\r\n", b"\n")
        if not any(hashlib.sha256(v).hexdigest() in manifest
                   for v in (original, raw, raw.replace(b"\n", b"\r\n"))):
            raise ValueError(f"Review version mismatch: {path.name}")
    pairs, keys, a, b = [index(read_csv(path)) for path in paths]
    if not pairs or pairs.keys() != keys.keys() or pairs.keys() != a.keys() or pairs.keys() != b.keys():
        raise ValueError("Different pair IDs")
    joined = []
    for pid, pair in pairs.items():
        row = keys[pid]
        i, j = [ids[row["uid_"+side]] for side in "AB"]
        left, right = items[i], items[j]
        same = left["camp"] == right["camp"]
        if (left["text"] != pair["text_A"] or right["text"] != pair["text_B"]
                or left["speaker"] == right["speaker"] or left["conf"] != right["conf"]
                or left["title"] != right["title"] or left["period"] != row["period"]
                or row["relation"] != ("within" if same else "between")):
            raise ValueError("Pair link failed")
        for r in (a[pid], b[pid]):
            validate_rating(r)
        x, y = [int(r["meaning_0_4"]) for r in (a[pid], b[pid])]
        agreed = a[pid]["same_topic"] == b[pid]["same_topic"] == "동일 안건"
        joined.append(dict(pair_id=pid, year=left["year"], period=row["period"],
                           type=left["type"], group=row["group"], title=left["title"],
                           relation=row["relation"], same_agenda=agreed,
                           mean_score=(x+y)/2 if x and y else None,
                           ai_a=x, ai_b=y, reviewer_a=a[pid], reviewer_b=b[pid],
                           text_A=pair["text_A"], text_B=pair["text_B"],
                           **{k:float(v[i] @ v[j]) for k, v in vectors.items()}))
    return joined


def summarize(rows):
    usable = [r for r in rows if r["mean_score"] is not None]
    groups = {}
    for g in sorted({r["group"] for r in usable}):
        block = [r for r in usable if r["group"] == g]
        cells = {k: [r for r in block if r["relation"] == k] for k in ("within", "between")}
        if not all(cells.values()):
            continue
        groups[g] = {k:{"n":len(rs), **{m:mean(r[m] for r in rs) for m in ("mean_score", *MODELS)}}
                     for k, rs in cells.items()}
    return {"pairs":len(rows), "usable":len(usable),
            "exact":sum(r["ai_a"] == r["ai_b"] for r in usable),
            "same_agenda":sum(r["same_agenda"] for r in rows),
            "within":sum(r["relation"] == "within" for r in usable),
            "between":sum(r["relation"] == "between" for r in usable),
            "correlations":{k:correlation(usable, k) for k in MODELS}, "matched_groups":groups,
            "meeting_balanced":{k:{m:mean(t[k][m] for t in groups.values())
                                  for m in ("mean_score", *MODELS)} for k in ("within", "between")}
            if groups else None}


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def disjoint_contrasts(primary, pair_members):
    """Post hoc check. Keep only comparisons involving four distinct speakers."""
    contrasts = []
    for a, b in combinations(primary, 2):
        if a["group"] != b["group"] or a["relation"] == b["relation"]:
            continue
        if a["relation"] != "within":
            a, b = b, a
        if len(pair_members[a["pair_id"]] | pair_members[b["pair_id"]]) != 4:
            continue
        contrasts.append({"group": a["group"], "within": a["pair_id"], "between": b["pair_id"],
                          "within_minus_between": a["mean_score"] - b["mean_score"]})
    return contrasts


def main():
    items, digest = corpus()
    vectors = matrices(items, digest)
    ids = {r["uid"]: i for i,r in enumerate(items)}
    result = json.loads((WORK / "groups.json").read_text(encoding="utf-8"))
    data = distances(result["groups"], vectors, ids)
    rows = bind(items, vectors, ids)
    same = [r for r in rows if r["same_agenda"]]
    primary = [r for r in same if r["type"] != "fixed" and r["mean_score"] is not None]
    pair_members = {k["pair_id"]: {items[ids[k["uid_"+s]]]["speaker"] for s in "AB"}
                    for k in read_csv(WORK / "pair_key.csv")}
    used = {r["uid_"+s] for r in read_csv(WORK / "pair_key.csv") for s in "AB"}
    filtered = {r["pair_id"] for r in primary}
    primary_ids = {r["uid_"+s] for r in read_csv(WORK / "pair_key.csv")
                   if r["pair_id"] in filtered for s in "AB"}
    report = {"sample_audit": result["audit"], "occurrences":len(items),
              "post_hoc_no_shared_member": disjoint_contrasts(primary, pair_members),
              "groups_both_camps":len(data)//len(MODELS), "unique_reviewed":len(used),
              "primary_unique_contexts":len(primary_ids),
              "primary_unique_members":len({items[ids[u]]["speaker"] for u in primary_ids}),
              "all":summarize(rows), "confirmed":summarize(same),
              "confirmed_no_fixed":summarize(primary),
              "bill_only":summarize([r for r in rows if r["type"] == "bill"])}
    write_table(OUT / "distances.csv", data)
    write_table(OUT / "scores.csv", [{k:v for k,v in r.items()
                if not k.startswith(("text_", "reviewer_"))} for r in rows])
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                 allow_nan=False)+"\n", encoding="utf-8")
    (WORK / "reviewed.html").write_text(build_page(rows, report), encoding="utf-8")
    for k in ("all", "confirmed", "confirmed_no_fixed", "bill_only"):
        part = report[k]
        print(k, part["pairs"], part["usable"], part["exact"], part["same_agenda"],
              {t: v["spearman"] for t, v in part["correlations"].items()})
    print(report["confirmed_no_fixed"]["meeting_balanced"])


if __name__ == "__main__":
    main()
