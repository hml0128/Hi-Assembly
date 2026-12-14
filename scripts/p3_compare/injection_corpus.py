"""Sample real 21st Assembly sentences for the controlled injection experiment."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from assembly.context_data import _speeches
from assembly.masking import mask, PARTY, RULING
from assembly.parties import PartyResolver
from assembly.tokenizer import SENT_RE, Tokenizer

CAMPS = ("democratic", "conservative")
MASTER = 170510


def folders(full):
    name = "injection_full" if full else "injection_pilot"
    return ROOT / "dataset" / name, ROOT / "results" / name


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                   encoding="utf-8")
    tmp.replace(path)


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def write_records(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=2) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",",":"))+"\n")
    tmp.replace(path)


def samples(source, maximum, audit):
    # Retain the lowest hashes within each camp. Avoid favoring long speeches.
    pools = {c:[] for c in CAMPS}
    resolver = PartyResolver()
    names = sorted({n for n, _ in resolver.by_name if len(n) >= 2}, key=lambda x:(-len(x),x))
    name_rx = re.compile("|".join(map(re.escape, names)))
    for info, text in _speeches(source, resolver, False):
        if not "2020-05-30" <= info["date"] < "2024-05-30":
            continue
        camp = info["camp"]
        audit["speeches_"+camp] += 1
        uid = f'{info["conf"]}:{info["seq"]}'
        rank = int.from_bytes(sha256(f"{MASTER}/{uid}".encode()).digest()[:8], "big")
        if len(pools[camp]) == maximum and -rank <= pools[camp][0][0]:
            continue
        eligible = [x.strip() for x in SENT_RE.split(text) if 24 <= len(x.strip()) <= 150]
        if not eligible:
            continue
        s = mask(random.Random(rank).choice(eligible), info["date"])
        s = name_rx.sub(" ", s.replace(PARTY, " ").replace(RULING, " "))
        s = " ".join(s.split())
        if len(s) < 18:
            continue
        heapq.heappush(pools[camp], (-rank, uid, info["stratum"], s))
        if len(pools[camp]) > maximum:
            heapq.heappop(pools[camp])
    seen = set()
    for order, uid, c, stratum, text in sorted(
            (-k, uid, c, s, x) for c, pool in pools.items() for k,uid,s,x in pool):
        if text in seen:
            continue
        seen.add(text)
        audit["sentences_"+c] += 1
        yield {"id":uid, "camp":c, "stratum":stratum, "text":text}


def tokenize(path, audit):
    from assembly.verified_nouns import analyze
    tokenizer = Tokenizer(num_workers=1)
    for i, row in enumerate(records(path), 1):
        tokens, hits = analyze(row["text"], tokenizer)
        if tokens:
            audit["content_tokens"] += len(tokens)
            audit["noun_hits"] += len(hits)
            yield {**row, "tokens":tokens, "hits":hits}
        if i % 5000 == 0:
            print("tokenized", i, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--samples-only", action="store_true")
    parser.add_argument("--reuse-samples", action="store_true")
    args = parser.parse_args()
    work, out = folders(args.full)
    source = ROOT / ("data/speeches.jsonl.gz" if args.full else "dataset/pilot-2022/speeches.jsonl.gz")
    samples_path = work / "sentences.jsonl.gz"
    if args.full:
        status = json.loads((ROOT/"results/full_corpus/status.json").read_text(encoding="utf-8"))
        if status["state"] not in ("complete", "complete_with_unavailable"):
            raise ValueError("Full corpus must finish before sampling")
    if not args.reuse_samples:
        counts = Counter()
        maximum = 90000 if args.full else 30000
        write_records(samples_path, samples(source, maximum, counts))
        save(work / "sample.json", dict(counts, cap_per_camp=maximum, source=source.name))
    stats = json.loads((work / "sample.json").read_text(encoding="utf-8"))
    print("21st Assembly", stats, flush=True)
    if not args.samples_only:
        stats = Counter(stats)
        write_records(work / "tokens.jsonl.gz", tokenize(samples_path, stats))
        save(out / "corpus.json", stats)
        print(stats, flush=True)


if __name__ == "__main__":
    main()
