"""Local, period-isolated source for the P2 comparison (one record per turn)."""

from __future__ import annotations
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from assembly.committees import committee_info
from assembly.masking import mask
from assembly.parties import PartyResolver, SpeakerJoin, is_member_speech
from scripts.p3_compare.injection_corpus import records, save, write_records
from scripts.p1_collect.crawl_minutes import single_instance, keep_awake

DATES = {"F1":(20,"2016-05-10","2017-05-10","2018-05-10"),
         "F2":(21,"2021-05-10","2022-05-10","2023-05-10")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def workdir(flip):
    return ROOT/"dataset"/f"p2_{flip.lower()}"


def source_files(flip):
    term = DATES[flip][0]
    with (ROOT/"data/api/meetings.csv").open(encoding="utf-8-sig",newline="") as f:
        manifest = {r["CONFER_NUM"]:r["DATE"] for r in csv.DictReader(f) if int(r["DAE"])==term}
    corpus = ROOT/"dataset/full_corpus"
    status = read(ROOT/"results/full_corpus/status.json")
    if not status.get("published") or status.get("parse_failures"):
        raise ValueError("No reconciled corpus")
    missing = sorted(manifest.keys() & set(status["unavailable_ids"]))
    paths = {cid:corpus/"chunks"/(cid+".jsonl.gz") for cid in sorted(manifest) if cid not in missing}
    db = sqlite3.connect((corpus/"index.sqlite").as_uri()+"?mode=ro",uri=True)
    try:
        expected={cid:json.loads(item)["digest"] for cid,item in db.execute("SELECT cid, info FROM cache")
                  if cid in paths}
    finally:
        db.close()
    if set(paths)!=set(expected):
        raise ValueError("Run full_corpus.py to build the verified meeting cache")
    for cid,path in paths.items():
        if digest(path)!=expected[cid]:
            raise ValueError("Meeting checksum mismatch: "+cid)
    stamp = hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
    return paths,manifest,missing,stamp


def members(paths,manifest,term):
    for cid,path in paths.items():
        for row in records(path):
            if str(row["conf"])!=cid or row["date"]!=manifest[cid] or int(row["dae"])!=term:
                raise ValueError("Wrong meeting metadata")
            if is_member_speech(row):
                yield row


def switched(events,lo,hi):
    return any(lo<=e["date"]<hi and e["kind"]=="member"
               and e["from_party"]!=e["to_party"] for e in events)


def rows(flip,paths,manifest,counts):
    term,lo,cut,hi=DATES[flip]
    resolver=PartyResolver()
    join=SpeakerJoin(resolver)
    join.learn(members(paths,manifest,term))
    in_window={k:v for k,v in paths.items() if lo<=manifest[k]<hi}
    print("Learned speaker IDs",len(join.memid),"meetings in window",len(in_window),flush=True)
    @lru_cache(maxsize=16000)
    def party(speaker,day):
        return resolver.party_on(speaker,term,day)
    @lru_cache(maxsize=3000)
    def committee(comm,day):
        if not comm or comm=="본회의":
            return "본회의"
        try:
            return committee_info(comm,day)["stratum"]
        except ValueError:
            return "?"
    changes={s for (s,t),evs in resolver.events.items() if t==term and switched(evs,lo,hi)}
    counts["switchers_in_register"]=len(changes)
    for r in members(in_window,manifest,term):
        counts["member_turns"]+=1
        speaker,_=join.member(r)
        day=r["date"]
        pid=party(speaker,day) if speaker else None
        if pid is None:
            counts["unresolved"]+=1
            continue
        period="pre" if day<cut else "post"
        counts[period]+=1
        st=committee(r["comm"],day)
        if st=="?":
            counts["unknown_committee"]+=1
        yield dict(conf=r["conf"],seq=r["seq"],date=day,period=period,
                   speaker=speaker,stratum=st,party=pid,switcher=speaker in changes,
                   text=mask(r["text"],day))
        if counts["member_turns"]%100000==0:
            print("Masked",counts["member_turns"],flush=True)


def prepare(flip):
    term,lo,cut,hi = DATES[flip]
    work=workdir(flip)
    work.mkdir(parents=True,exist_ok=True)
    out=work/"turns.jsonl.gz"
    meta=work/"source.json"
    with single_instance(work/".turns.lock"):
        paths,manifest,missing,stamp=source_files(flip)
        print("Verified",len(paths),"meetings in assembly",term,flush=True)
        code=[digest(p) for p in (Path(__file__),ROOT/"src/assembly/masking.py",
              ROOT/"src/assembly/parties.py",ROOT/"src/assembly/committees.py",
              ROOT/"data/party_lineage.csv", ROOT/"data/member_party_events.csv",
              ROOT/"data/member_elected_party.csv",ROOT/"data/api/members.csv",ROOT/"data/committee_lineage.csv")]
        if meta.exists() and out.exists():
            old=read(meta)
            if (old.get("manifest")==stamp and old.get("code")==code
                    and old.get("sha256")==digest(out) and old.get("flip")==flip):
                return old
        counts=Counter()
        write_records(out,rows(flip,paths,manifest,counts))
        data=dict(flip=flip,term=term,manifest=stamp,code=code,sha256=digest(out),counts=counts,
                  meetings=sum(lo<=manifest[k]<hi for k in paths),
                  missing=[k for k in missing if lo<=manifest[k]<hi])
        save(meta,data)
        print("Source ready",counts,flush=True)
        return data


if __name__=="__main__":
    keep_awake()
    prepare("F1")
