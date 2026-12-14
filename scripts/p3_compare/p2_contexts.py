"""Prepare P2 +/-10-token windows locally. Never cross a sentence or a speech boundary."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
from itertools import islice
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts.p3_compare.p2_source import DATES, workdir, prepare, digest, read, keep_awake, single_instance
from scripts.p3_compare.injection_corpus import records, save, write_records
from assembly.tokenizer import Tokenizer, SENT_RE, MASK_RE, USERDICT, KIWI_VERSION
from assembly.parties import PartyResolver
from assembly.masking import RULING, PARTY

SPEC=ROOT/"docs/p2_spec.json"
PARTIES=ROOT/"docs/p2_parties.json"
WINDOW=10
BATCH=512
BLOCK=16384


def tokenizer(workers):
    if version("kiwipiepy")!=KIWI_VERSION or version("kiwipiepy_model")!="0.25.0":
        raise ValueError("Use the project's pinned Kiwi tokenizer and model")
    tok=Tokenizer(num_workers=workers,userdict=None)
    for line in USERDICT.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            tok.kiwi.add_user_word(line.strip(),"NNP",5.0)
    return tok


def segments(batch,tok):
    # Tokenize exactly the same parts as Tokenizer.segments, batching only
    # the independent Kiwi calls to avoid several full worker processes.
    tasks=[]
    sentences=[]
    for doc,r in enumerate(batch):
        for sentence,part in enumerate(SENT_RE.split(r["text"])):
            if not part:
                continue
            pieces=[]
            for piece in MASK_RE.split(part):
                if not piece:
                    continue
                if MASK_RE.fullmatch(piece):
                    pieces.append(piece)
                else:
                    tasks.append(piece)
                    pieces.append(None)
            sentences.append((doc,sentence,pieces))
    stream=iter(tok.kiwi.tokenize(tasks)) if tasks else iter(())
    for doc,sentence,pieces in sentences:
        tokens=[]
        for p in pieces:
            if p is None:
                tokens.extend(tok._morphs(next(stream)))
            else:
                tokens.append(p)
        if tokens:
            yield doc,sentence,tokens
    if next(stream,None) is not None:
        raise ValueError("Unconsumed Kiwi result")


def contexts(tokens,words,banned):
    for i,t in enumerate(tokens):
        if t in words:
            window=tokens[max(0,i-WINDOW):i]+tokens[i+1:i+1+WINDOW]
            yield i,t,[w for w in window if w not in banned and w!=t]


def build_rows(turns,tok,words,banned,parties,counts):
    for start in range(0,len(turns),BATCH):
        batch=turns[start:start+BATCH]
        for i,s,tokens in segments(batch,tok):
            counts["tokens"]+=len(tokens)
            counts["sentences"]+=1
            for j,t,around in contexts(tokens,words,banned):
                r=batch[i]
                party=parties[r["party"]]
                counts["contexts"]+=1
                if not around:
                    counts["empty"]+=1
                yield {**{key:r[key] for key in ("speaker","stratum","period","switcher","date","conf","seq")},
                       "term":t,"tokens":around,"camp":party["camp"],"wide":party["camp_wide"],
                       "sentence":s,"offset":j}


def cell_key(r,flip):
    return (r["term"],"|".join((flip,r["camp"],r["period"])))


def counts_check(paths,flip,spec):
    seen=defaultdict(set)
    counts=Counter()
    total=0
    term,lo,cut,hi=DATES[flip]
    for path in paths:
        for r in records(path):
            total+=1
            if not (lo<=r["date"]<hi and (r["period"]=="pre")== (r["date"]<cut)):
                raise ValueError("Wrong period in cache")
            if r["camp"] in {"con","dem"}:
                k=cell_key(r,flip)
                counts[k]+=1
                seen[k].add(r["speaker"])
    difference=[]
    checked=0
    for w in spec["words"]:
        for k,ref in w["cells"].items():
            if not k.startswith(flip+"|"):
                continue
            key=(w["term"],k)
            checked+=1
            actual={"usages":counts[key],"speakers":len(seen[key])}
            if ref!=actual:
                difference.append(dict(term=key[0],cell=k,reference=ref,actual=actual))
    return dict(checked_cells=checked,differences=difference,total_contexts=total)


def materialize(flip,source,workers=4):
    if not 1<=workers<=16:
        raise ValueError("Invalid worker count")
    work=workdir(flip)
    if (source["flip"]!=flip or source["term"]!=DATES[flip][0] or
            source["sha256"]!=digest(work/"turns.jsonl.gz")):
        raise ValueError("Wrong or changed speech sample")
    spec=read(SPEC)
    parties=read(PARTIES)
    words={x["term"] for x in spec["words"]}
    banned={name for name,term in PartyResolver().by_name if term==source["term"]}|{RULING,PARTY}
    hashes=[digest(path) for path in (Path(__file__),SPEC,PARTIES,USERDICT,ROOT/"src/assembly/tokenizer.py")]
    key=hashlib.sha256(json.dumps([source["sha256"],hashes]).encode()).hexdigest()
    folder=work/"windows"/key
    folder.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic()
    files=[]
    total=Counter()
    tok=None
    with single_instance(work/".segments.lock"):
        reader=records(work/"turns.jsonl.gz")
        while turns:=list(islice(reader,BLOCK)):
            file=folder/f"{len(files):04d}.jsonl.gz"
            state=file.with_suffix(".meta")
            existing=read(state) if state.exists() else {}
            if not file.exists() or existing.get("sha256")!=digest(file):
                if tok is None:
                    tok=tokenizer(workers)
                counts=Counter(turns=len(turns))
                write_records(file,build_rows(turns,tok,words,banned,parties,counts))
                existing=dict(sha256=digest(file),counts=counts)
                save(state,existing)
            files.append(file)
            total.update(existing["counts"])
            print(f"{flip} {total['turns']:,} turns {total['contexts']:,} hits {time.monotonic()-t0:.1f}s",flush=True)
        if not files or total["turns"]!=source["counts"]["pre"]+source["counts"]["post"]:
            raise ValueError("Wrong number of turns")
        audit=counts_check(files,flip,spec)
        state=dict(flip=flip,key=key,counts=total,source_sha256=source["sha256"],
                   spec_sha256=digest(SPEC),parties_sha256=digest(PARTIES),
                   files={f.name:digest(f) for f in files},**audit)
        save(work/"windows.json",state)
        print("Gate check",audit["checked_cells"],"differences",len(audit["differences"]),flush=True)
        if audit["differences"] or audit["checked_cells"]!=108 or audit["total_contexts"]!=total["contexts"]:
            raise ValueError("Check the reference counts in windows.json before scoring")
        return files


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    keep_awake()
    materialize("F1",prepare("F1"),args.workers)
