"""Score matched text substitutions and controls with TR, PPMI and frozen LMs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare.injection_corpus import folders, records, save, MASTER
from scripts.p3_compare.injection_prepare import LEVELS, TIERS
from scripts.p3_compare.injection_stats import summarize
from core.embed import TemporalReferencing, cos_dist
from core.baselines import ppmi_raw_scores

CONDITIONS = ("positive", "C1", "C2", "C3")


def interventions(job, docs, level):
    """Nested edits. One independently sampled sentence per source speech.
    C3 thins the largest committee stratum, not all occurrences.
    """
    b = job["B"]
    n = len(b)
    k = round(level*n)
    if not (0 < k <= n//2 and len(job["A"]) == n):
        raise ValueError("Incompatible sample size")
    strata = [docs[i]["stratum"] for i in b]
    if len(set(strata)) < 2:
        raise ValueError("Topic control needs at least two strata")
    major, size = Counter(strata).most_common(1)[0]
    quota = max(1, round(level*size))
    removed = set([i for i in b if docs[i]["stratum"] == major][:quota])
    c3 = [i for i in b if i not in removed]
    changes = {"C1":b, "C2":b[k:], "C3":c3}
    for tier in TIERS:
        injected = job[tier]["contexts"][:k]
        sample = b[k:] + injected
        if len(sample) != n or len({docs[i]["source"] for i in sample}) != n:
            raise ValueError("A positive must retain n distinct sources")
        changes[tier] = sample
    return changes


def documents(path, vocab):
    stoi = {w:i for i,w in enumerate(vocab)}
    docs = []
    for row in records(path):
        if len(docs) != row["id"] or row["tokens"][row["index"]] != row["word"]:
            raise ValueError("Wrong occurrence index")
        # Distinguish each tracked focus from incidental occurrences of the
        # same noun in other trials' context. Preserve all neighbouring tokens.
        words = row["tokens"]
        if words.count(row["word"]) != 1:
            raise ValueError("Ambiguous focus")
        row_id = stoi.setdefault("focus/"+row["word"],len(stoi))
        arr = [stoi.get(w,-1) for w in words] + [-1]*3
        arr[row["index"]] = row_id
        docs.append({"ids":np.asarray(arr,dtype=np.int32), "stratum":row["stratum"],
                     "source":row["source"], "target_id":row_id, "word":row["word"]})
    return docs, stoi


def count_scores(jobs, docs, stoi, sets):
    a = [docs[i] for job in jobs for i in job["A"]]
    b = [docs[i] for ids in sets for i in ids]
    ids = [stoi["focus/"+j["target"]] for j in jobs]
    model = TemporalReferencing(dim=100, window=3, seed=MASTER).fit({"A":a, "B":b}, stoi)
    if (not np.array_equal(model.counts["A"][ids], [len(j["A"]) for j in jobs])
            or not np.array_equal(model.counts["B"][ids], list(map(len, sets)))):
        raise ValueError("TR target frequencies differ from the planned manipulation")
    d = cos_dist(model.vecs["A"][ids],model.vecs["B"][ids])
    raw = ppmi_raw_scores(model.P, len(stoi), 0, 1)[ids]
    if not np.isfinite(d).all() or not np.isfinite(raw).all():
        raise ValueError("Empty PPMI or non-finite embedding")
    return [{"tr":float(x), "ppmi":float(y),
             "freq":abs(math.log(len(job["A"])/len(selected)))} for job, selected, x, y in
            zip(jobs,sets,d,raw,strict=True)]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def count_stamp(work):
    h = hashlib.sha256()
    for f in (work/"panel.json", work/"contexts.jsonl.gz", Path(__file__),
              Path(__file__).with_name("injection_prepare.py"), ROOT/"src/core/embed.py",
              ROOT/"src/core/baselines.py"):
        h.update(digest(f).encode())
    return h.hexdigest()


def schedule(jobs, docs):
    # Compute the three controls once per rate, shared between donor tiers.
    yield "C1", 0.0, [j["B"] for j in jobs]
    for p in LEVELS:
        changes = [interventions(j,docs,p) for j in jobs]
        for condition in ("C2","C3",*TIERS):
            yield condition, p, [x[condition] for x in changes]


def tr_runs(panel, work, out):
    t0 = time.monotonic()
    docs, stoi = documents(work/"contexts.jsonl.gz", panel["vocab"][:2500])
    cache = work / "tr"
    stamp = count_stamp(work)
    elapsed = []
    for seed in range(4):
        jobs = [job for job in panel["jobs"] if job["seed"] == seed]
        for cond, rate, sets in schedule(jobs, docs):
            check = cache / f"{seed}-{cond}-{rate:.2f}.json"
            old = json.loads(check.read_text(encoding="utf-8")) if check.exists() else {}
            if old.get("stamp") == stamp:
                elapsed.append(old["seconds"])
                continue
            started = time.monotonic()
            scores = count_scores(jobs, docs, stoi, sets)
            elapsed.append(time.monotonic() - started)
            save(check, {"stamp":stamp, "scores":scores, "seconds":elapsed[-1]})
            if cond in ("random","C1"):
                print("TR",seed,rate,round(time.monotonic()-t0,1),"s", flush=True)
    save(out/"count_model.json", dict(fits=len(elapsed), dim=100,window=3,
          kept_vocabulary=2500, m2="TemporalReferencing", stamp=stamp,
          elapsed_seconds=round(sum(elapsed),1)))


def lm_scores(vectors, a, b):
    x = vectors[a].mean(axis=0, dtype=np.float64)
    y = vectors[b].mean(axis=0, dtype=np.float64)
    xy = x @ y
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    if scale <= 1e-12:
        raise ValueError("Undefined prototype")
    return {"prt":float(1-xy/scale), "apd":float(1-xy)}


def evaluate(panel, work, out):
    specs = json.loads((out/"lm.json").read_text(encoding="utf-8"))
    if digest(work/"contexts.jsonl.gz") != specs["source_sha256"]:
        raise ValueError("LM input changed")
    vecs = {}
    for tag in ("base","tuned"):
        path = work / f"{tag}.npy"
        if digest(path) != specs["models"][tag]["matrix_sha256"]:
            raise ValueError("Changed LM matrix")
        vecs[tag] = np.load(path, mmap_mode="r", allow_pickle=False)
    docs = [{k:r[k] for k in ("source","word","stratum")} for r in records(work/"contexts.jsonl.gz")]
    if any(len(x) != len(docs) for x in vecs.values()):
        raise ValueError("Incomplete LM encoding")
    stamp = count_stamp(work)
    rows = []
    for seed in range(4):
        jobs = [job for job in panel["jobs"] if job["seed"] == seed]
        data = {}
        for cond,p,sets in schedule(jobs,docs):
            tr = json.loads((work/"tr"/f"{seed}-{cond}-{p:.2f}.json").read_text(encoding="utf-8"))
            if tr["stamp"] != stamp:
                raise ValueError("TR cache mismatch")
            cells = []
            for j, chosen, s in zip(jobs,sets,tr["scores"],strict=True):
                if any(docs[i]["word"] != j["target"] for i in chosen+j["A"]):
                    raise ValueError("Target changed")
                for tag, matrix in vecs.items():
                    s.update({f"{tag}_{metric}":v for metric,v in lm_scores(matrix,j["A"],chosen).items()})
                cells.append((len(chosen),s))
            data[cond,p] = cells
        for i,job in enumerate(jobs):
            for p in LEVELS:
                for tier in TIERS:
                    for condition in CONDITIONS:
                        key = tier if condition == "positive" else condition
                        n,s = data[key,0.0 if key=="C1" else p][i]
                        rows.append(dict(seed=seed, tier=tier, p=p,target=job["target"],
                            donor=job[tier]["donor"], rank=job[tier]["rank"], condition=condition,
                            original_n=len(job["A"]), actual_n=n,
                            replaced=round(p*n) if condition=="positive" else 0, scores=s))
    result = summarize(rows)
    with (out/"scores.csv").open("w", encoding="utf-8-sig",newline="") as f:
        flat = [dict({k:v for k,v in r.items() if k!="scores"}, **r["scores"]) for r in rows]
        sheet = csv.DictWriter(f,fieldnames=list(flat[0]))
        sheet.writeheader()
        sheet.writerows(flat)
    save(out/"summary.json",result)
    for control, values in result["primary"]["controls"].items():
        print(control,{name:round(v["auc"],4) for name,v in values.items()},flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    p.add_argument("--count-only", action="store_true")
    args = p.parse_args()
    work,out = folders(args.full)
    panel = json.loads((work/"panel.json").read_text(encoding="utf-8"))
    tr_runs(panel, work, out)
    if not args.count_only:
        evaluate(panel, work, out)


if __name__ == "__main__":
    main()
