"""Prepare matched word-level intervention panels from real 21st Assembly sentences.

No model score is used in pairing. The unedited background is used once to
identify rank 11–50 neighbours, and is kept separate from the evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare.injection_corpus import CAMPS, MASTER, folders, records, save, write_records
from assembly.tokenizer import Tokenizer
from assembly.verified_nouns import coda, transplant
from core.embed import cooc, ppmi, svd_embed

LEVELS = (.05, .10, .20, .35, .50)
TIERS = ("near", "random")


def rng_for(*values):
    seed = sha256(json.dumps([MASTER, *values], ensure_ascii=False).encode()).digest()
    return random.Random(int.from_bytes(seed[:8], "big"))


def inventory(path):
    hits, free, counts = Counter(), Counter(), Counter()
    loc = defaultdict(lambda: [[], []])
    strata = []
    for i, r in enumerate(records(path)):
        tokens = r["tokens"]
        hits.update(h["word"] for h in r["hits"])
        counts.update(tokens)
        camp = CAMPS.index(r["camp"])
        strata.append(r["stratum"])
        for h in r["hits"]:
            w = h["word"]
            if h["independent"]:
                free[w] += 1
                if (len(tokens) >= 5 and r["text"].count(w) == 1 and tokens.count(w) == 1):
                    loc[w][camp].append(i)
    eligible = {w:ids for w, ids in loc.items() if free[w]*2 >= hits[w] and len(ids[1]) >= 5}
    return counts, eligible, strata


def pooled_basis(path, counts, loc, maximum=5000):
    vocab = [w for w,n in counts.most_common(maximum) if n >= 5]
    stoi = {w:i for i,w in enumerate(vocab)}
    v = len(vocab)
    matrix = sp.csr_matrix((v,v), dtype=np.float64)
    arr = []
    for row in records(path):
        arr.extend(stoi.get(w, -1) for w in row["tokens"])
        arr.extend([-1]*3)
        if len(arr) > 250000:
            matrix += cooc(np.asarray(arr, dtype=np.int32), v, 3)
            arr.clear()
    if arr:
        matrix += cooc(np.asarray(arr, dtype=np.int32), v, 3)
    words = sorted(w for w in loc if w in stoi)
    if len(words) < 52:
        raise ValueError("Not enough independent common nouns to form neighbour strata")
    basis = svd_embed(ppmi(matrix), dim=min(100, v-1), seed=MASTER)
    return words, basis[[stoi[w] for w in words]], vocab


def donor_pools(words, vectors, loc, strata, n):
    # Rank only within the same eligible NNG dictionary, BEFORE coda filtering.
    pools = {}
    for i,w in enumerate(words):
        left, right = loc[w]
        if min(len(left),len(right)) < n or len({strata[j] for j in right}) < 2:
            continue
        sim = vectors @ vectors[i]
        sim[i] = -np.inf
        sorted_ids = np.argsort(-sim, kind="stable")
        near, far = [], []
        for rank,j in enumerate(sorted_ids[:50],1):
            d = words[j]
            if (rank >= 11 and coda(w) == coda(d) and len(loc[d][1]) >= n
                    and w not in d and d not in w):
                near.append((d,rank))
        # Random donors are outside the 50 closest nouns.
        if near:
            for rank,j in enumerate(sorted_ids[50:-1],51):
                d = words[j]
                if coda(w) == coda(d) and len(loc[d][1]) >= n and w not in d and d not in w:
                    far.append((d,rank))
            if far:
                pools[w] = {"near":near, "random":far}
    return pools


def source_panel(path, n, count):
    counts, loc, strata = inventory(path)
    words, basis, vocab = pooled_basis(path, counts, loc)
    pools = donor_pools(words, basis, loc, strata, n)
    print("eligible nouns",len(words),"targets",len(pools),"per camp",n,flush=True)
    if len(pools) < 6:
        raise ValueError("Insufficient matched noun pool")
    order = sorted(pools)
    rng_for("target").shuffle(order)
    dev_n = min(20, max(1, len(order)//10))
    dev, candidates = order[:dev_n], order[dev_n:]
    workload = min(count, len(candidates))
    # Reserve extra candidates, never recycle a target within one seed.
    jobs, needed, usage = [], set(), Counter()
    for seed in range(4):
        reserve = list(dev if seed == 0 else candidates)
        rng_for("reserve", seed).shuffle(reserve)
        reserve.sort(key=lambda t: usage[t])
        desired = len(dev) if seed == 0 else workload
        for w in reserve[:desired]:
            usage[w] += 1
        for w in reserve[:desired+12]:
            picks = {}
            for camp, ids in zip(("A","B"), loc[w]):
                rng = rng_for(w,seed,camp)
                selected = rng.sample(ids,n)
                if camp == "B" and len({strata[j] for j in selected}) < 2:
                    alternatives = [j for j in ids if strata[j] != strata[selected[0]]]
                    selected[-1] = rng.choice(alternatives)
                    rng.shuffle(selected)
                picks[camp] = selected
                needed.update(selected)
            for tier in TIERS:
                rng = rng_for(w,seed,tier)
                options = rng.sample(pools[w][tier], min(3,len(pools[w][tier])))
                picks[tier] = []
                for d,rank in options:
                    indices = rng.sample(loc[d][1], min(len(loc[d][1]), n))
                    needed.update(indices)
                    picks[tier].append((d,rank,indices))
            jobs.append((seed,w,picks,desired))
    return jobs, needed, vocab, dict(eligible_nouns=len(words), eligible_targets=len(pools),
                                      dev_targets=dev, requested=count, per_camp=n)


def changed_donor(target, options, source, tokenizer, n, audit):
    for d, rank, ids in options:
        accepted, attempted = [], 0
        for j in ids:
            row = source[j]
            if target in row[1]:
                continue
            h = row[4][d]
            attempted += 1
            change = transplant(row[1], h, target, tokenizer)
            if change:
                text, tokens, new_hit = change
                accepted.append((row[0], text, row[2], tokens, new_hit))
            if len(accepted) == n//2:
                break
        audit["attempted"] += attempted
        audit["rejected"] += attempted - len(accepted)
        if len(accepted) == n//2 and 5*(attempted - len(accepted)) <= attempted:
            return d, rank, accepted, attempted
        audit["skipped_donors"] += 1
    return None


def prepare(path, work, out, n, count):
    if n < 20 or n % 20:
        raise ValueError("Need a positive multiple of 20 sentences for exact edits")
    jobs, needed, vocab, stats = source_panel(path, n, count)
    wanted = {w for _,w,_,_ in jobs}
    wanted.update(d for _,_,p,_ in jobs for t in TIERS for d,_,_ in p[t])
    source = {}
    for j,r in enumerate(records(path)):
        if j in needed:
            source[j] = (r["id"],r["text"],r["stratum"],r["tokens"],
                         {h["word"]:h for h in r["hits"] if h["word"] in wanted and h["independent"]})
    del needed
    tokenizer = Tokenizer(num_workers=1)
    ids, data, panels = {}, [], []
    audit, finished = Counter(), Counter()

    def add(entry):
        uid, text, stratum, tokens, h = entry
        key = (uid, h["word"], text)
        if key not in ids:
            idx = len(data)
            ids[key] = idx
            assert text[h["start"]:h["end"]] == h["word"]
            assert tokens.count(h["word"]) == 1 and tokens[h["index"]] == h["word"]
            data.append(dict(id=idx, text=text, source=uid, stratum=stratum, tokens=tokens,
                             word=h["word"], start=h["start"], end=h["end"], index=h["index"]))
        return ids[key]

    for seed,w,picks,desired in jobs:
        if finished[seed] >= desired:
            continue
        options = {t:changed_donor(w, picks[t],source,tokenizer,n,audit) for t in TIERS}
        if not all(options.values()):
            audit["skipped_jobs"] += 1
            continue
        job = {"seed":seed, "target":w}
        for camp in ("A","B"):
            job[camp] = [add((*source[j][:4],source[j][4][w])) for j in picks[camp]]
        for tier, (donor, rank, accepted, attempts) in options.items():
            job[tier] = dict(donor=donor, rank=rank, contexts=[add(x) for x in accepted],
                             attempts=attempts)
        panels.append(job)
        finished[seed] += 1
        if len(panels) % 25 == 0:
            print("verified", len(panels), dict(finished), flush=True)
    if any(not finished[s] for s in range(4)):
        raise ValueError("No evaluable jobs in one or more seeds")
    stats.update(audit)
    stats.update(by_seed=dict(finished), unique_test_targets=len({j["target"] for j in panels if j["seed"]}),
                 n_contexts=len(data), verified_swaps=len(panels)*n, levels=LEVELS)
    work.mkdir(parents=True, exist_ok=True)
    write_records(work / "contexts.jsonl.gz", data)
    save(work / "panel.json", {"vocab":vocab,"jobs":panels})
    save(out / "sampling.json", stats)
    print(stats, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--n", type=int)
    args = p.parse_args()
    work,out = folders(args.full)
    prepare(work / "tokens.jsonl.gz", work, out, args.n or (60 if args.full else 20), args.count)


if __name__ == "__main__":
    main()
