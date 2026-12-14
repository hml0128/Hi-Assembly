"""Compare responsibility contexts on both changeovers, with same-member controls.

Collect matched turns from immutable per-meeting files during the crawl. Only
publish after the final contexts and meeting manifests are reconciled.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from scripts.p1_collect.crawl_minutes import single_instance, keep_awake
from scripts.p3_compare.check_permutations import adjust
from scripts.p3_compare.full_corpus import sha
from scripts.p3_compare.full_responsibility import inventory, YEARS
from scripts.p3_compare.injection_corpus import records, save
from scripts.p3_compare.run_comparison import TERMS
from assembly.compare_contexts import BOOTSTRAPS, SEED, key, compare
from assembly.context_data import iter_controls
from assembly.context_distances import context_distances
from assembly.context_permutation import randomization_check
from assembly.parties import PartyResolver
from assembly.stance_features import StanceTokenizer

WORK = ROOT/"dataset/full_responsibility"
OUT = ROOT/"results/full_responsibility"
SOURCE = ROOT/"dataset/full_corpus/chunks"
SUFFIX = ".jsonl.gz"
FIELDS = ("conf","seq","term","tokens","total_tokens","mentions","year","period","speaker","camp")


def extract(cid, resolver, tokenizer):
    path = WORK/"chunks"/(cid+SUFFIX)
    rows = [{k:r[k] for k in FIELDS} for r in records(path)]
    if not rows:
        return []
    if any(r["conf"]!=cid or r["term"]!="책임" for r in rows):
        raise ValueError("Unexpected target")
    return [(r["seq"],r["control_seq"],r["tokens"])
            for r in iter_controls(SOURCE/(cid+SUFFIX),rows,TERMS,resolver=resolver,tokenize=tokenizer)]


def pair(rows, matches):
    index = {key(r):r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate context")
    controls = {}
    used = set()
    for cid, group in matches:
        for seq, other, tokens in group:
            k = cid, seq, "책임"
            r = index[k]
            if (seq == other or (cid,other) in used or k in controls
                    or len(tokens) != len(r["tokens"]) or not tokens):
                raise ValueError("Invalid matched control")
            used.add((cid,other))
            controls[k] = dict(r, control_seq=other, tokens=tokens)
    return controls


def analysis(rows, controls, pilot, permutations=999):
    tests = []
    summaries = {}
    for year in YEARS:
        result = {}
        for subset in ("all","outside_pilot"):
            sample = [r for r in rows if r["year"] == year and
                      (subset == "all" or r["conf"] not in pilot)]
            pre, post = [[r for r in sample if r["period"]==period] for period in ("pre","post")]
            current = compare(pre,post,controls)
            current.update(meetings=len({r["conf"] for r in sample}), speeches=len(sample),
                           mentions=sum(r["mentions"] for r in sample))
            if subset == "all":
                current["distances"] = context_distances(pre, post)
                perm = randomization_check(pre,post,permutations)
                for part in ("pre_unseen","post_unseen"):
                    if part in perm:
                        if abs(current["models"]["logit"][part]["auc"]-perm[part]["auc"]) > 1e-10:
                            raise ValueError("Permutation AUC mismatch")
                        tests.append(perm[part])
                current["permutation"] = perm
            result[subset] = current
            print(year, subset, current["speeches"], "speeches", flush=True)
        summaries[year] = result
    adjust(tests)
    return dict(years=summaries, n_tests=len(tests), seed=SEED, bootstrap=BOOTSTRAPS,
                excluded_control_terms=TERMS, pilot_meetings=len(pilot))


def run(db, follow):
    db.execute("CREATE TABLE IF NOT EXISTS controls (cid TEXT PRIMARY KEY, signature TEXT, pairs TEXT)")
    cache = dict(db.execute("SELECT cid,signature FROM controls"))
    resolver = PartyResolver()
    tokenizer = StanceTokenizer(num_workers=1)
    pilot = set()
    for year in YEARS:
        file = ROOT/f"dataset/pilot-{year}/meetings.json"
        pilot.update(k for k,v in json.loads(file.read_text(encoding="utf-8")).items() if v)
    version = [sha(ROOT/"src/assembly"/p) for p in ("context_data.py","stance_features.py","parties.py")]
    while True:
        status = OUT/"status.json"
        parent = json.loads(status.read_text(encoding="utf-8")) if status.exists() else {}
        if parent.get("state") == "incomplete":
            raise ValueError("Unpublished upstream corpus")
        chunks = inventory(WORK/"chunks", SUFFIX)
        sources = inventory(SOURCE, SUFFIX)
        todo = 0
        for cid, st in sorted(chunks.items()):
            sig = json.dumps([st,sources[cid],TERMS,version])
            if cache.get(cid) == sig:
                continue
            matched = extract(cid,resolver,tokenizer)
            with db:
                db.execute("INSERT OR REPLACE INTO controls VALUES(?,?,?)",
                           (cid,sig,json.dumps(matched, ensure_ascii=False)))
            cache[cid] = sig
            todo += 1
            if todo % 100 == 0:
                print("Matched meetings",len(cache),flush=True)
        if parent.get("published"):
            break
        print("Control cache",len(cache), "meetings", flush=True)
        if not follow:
            return
        time.sleep(100)
    keep_awake()
    path = WORK/"contexts.jsonl.gz"
    if (len(chunks) != parent["processed_meetings"] or sha(path)!=parent["contexts_sha256"]
            or cache.keys()!=chunks.keys()):
        raise ValueError("Context cache mismatch")
    rows = [{k:r[k] for k in FIELDS} for r in records(path)]
    if len(rows) != parent["speeches"]:
        raise ValueError("Speech count mismatch")
    controls=pair(rows,((c,json.loads(p)) for c,p in db.execute("SELECT cid,pairs FROM controls")))
    del tokenizer, resolver
    result=analysis(rows,controls,pilot)
    result["contexts_sha256"] = parent["contexts_sha256"]
    save(OUT/"transfer.json",result)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--follow",action="store_true")
    args=p.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    with single_instance(WORK/".transfer.lock"), closing(sqlite3.connect(WORK/"controls.sqlite")) as db:
        run(db,args.follow)
