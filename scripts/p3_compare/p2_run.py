"""Turnover comparison by concept. Default to F1, isolate the single F2 evaluation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.p3_compare.injection_corpus import records, save
from scripts.p3_compare.p2_source import DATES, prepare, read, workdir, digest, keep_awake, single_instance
from scripts.p3_compare.p2_contexts import SPEC, PARTIES, materialize, KIWI_VERSION
from scripts.p3_compare.p2_model import fit_word, FOLDS, MIN_ACCURACY
from scripts.p3_compare.p2_report import render

GROUPS = ("status","identity","identity_security")
ACTING = ("2016-12-09","2017-05-10")


def environment():
    packages=("kiwipiepy","kiwipiepy_model","numpy","scipy","scikit-learn","threadpoolctl")
    current={name:version(name) for name in packages}
    if (current["kiwipiepy"],current["kiwipiepy_model"])!=(KIWI_VERSION,"0.25.0"):
        raise ValueError("Use the same Kiwi versions even when loading cached sentences")
    return current


def check_final(f1,plan,versions):
    if f1.get("flip")!="F1" or f1.get("protocol")!=plan:
        raise ValueError("Freeze and check F1 with this implementation first")
    if f1.get("versions")!=versions:
        raise ValueError("Version mismatch with the F1 report. Check requirements-p2.txt")


def variants(flip):
    return ["main","wide","stable"] + (["no_acting"] if flip=="F1" else [])


def select(r,variant):
    if variant=="wide":
        return {"pro":"dem","con":"con"}.get(r["wide"])
    if variant=="stable" and r["switcher"]:
        return None
    if variant=="no_acting" and ACTING[0]<=r["date"]<ACTING[1]:
        return None
    if variant not in ("main","stable","no_acting"):
        raise ValueError("Unknown sensitivity")
    return r["camp"] if r["camp"] in ("dem","con") else None


def compare_rates(rows,variant,subset):
    if subset not in {"analysis","core"}:
        raise ValueError("Unknown subset")
    keep=[r for r in rows if r["group"] in GROUPS and r["variant"]==variant
          and (subset=="analysis" or r["core"])]
    stats=dict(variant=variant,subset=subset)
    table=[]
    for group in ("status","identity"):
        candidates=[r for r in keep if (r["group"]=="status")== (group=="status")]
        eligible=[r for r in candidates if r["passed"] and r["post_accuracy"] is not None]
        if any(type(r["reversed"]) is not bool or r["reversed"]!=(r["post_accuracy"]<.5)
               for r in eligible):
            raise ValueError("Inconsistent reversal flag")
        below=sum(r["reversed"] for r in eligible)
        stats[group+"_n"]=len(candidates)
        stats[group+"_pass"]=len(eligible)
        stats[group+"_below"]=below
        stats[group+"_rate"]=below/len(eligible) if eligible else None
        table.append([below,len(eligible)-below])
    testable=all(sum(r)>0 for r in table)
    stats["p"]=float(fisher_exact(table,alternative="two-sided").pvalue) if testable else None
    stats["rate_difference"]=stats["status_rate"]-stats["identity_rate"] if testable else None
    return stats


def score_word(word,rows,variant):
    model_rows=[]
    speakers=defaultdict(set)
    counts=Counter()
    empty=0
    for r in rows:
        camp=select(r,variant)
        if camp is None:
            continue
        group=r["period"]
        speakers[group].add(r["speaker"])
        counts[group,camp]+=1
        empty+=not r["tokens"]
        model_rows.append(dict(camp=camp,period=group,speaker=r["speaker"],tokens=r["tokens"],
                               stratum=r["stratum"]))
    record=dict(term=word["term"], group=word["group"], core=word["core"],variant=variant,
                empty_contexts=empty)
    for period in ("pre","post"):
        for camp in ("con","dem"):
            record["n_"+period+"_"+camp]=counts[period,camp]
        record["n_"+period]=counts[period,"con"]+counts[period,"dem"]
        record["speakers_"+period]=len(speakers[period])
    record.update(fit_word(model_rows))
    return record


def by_word(paths,words,folder):
    # Use local per-word buckets so memory grows with the most frequent noun.
    import gzip
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=folder,prefix="byword-") as temp:
        root=Path(temp)
        buckets={word["term"]:root/f"{i}.jsonl.gz" for i,word in enumerate(words)}
        with ExitStack() as stack:
            streams={w:stack.enter_context(gzip.open(p,"wt",encoding="utf-8",compresslevel=1))
                     for w,p in buckets.items()}
            for path in paths:
                for r in records(path):
                    bucket=streams[r.pop("term")]
                    for k in ("offset","conf","seq","sentence"):
                        r.pop(k)
                    bucket.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
        for word in words:
            yield word,list(records(buckets[word["term"]]))


def protocol():
    # Normalize line endings so a checkout on another OS gets the same plan hash.
    files=[Path(__file__).with_name("p2_"+s+".py") for s in ("source","contexts","model","run")]
    files.extend([SPEC,PARTIES,ROOT/"src/assembly/tokenizer.py",ROOT/"src/assembly/masking.py",
                  ROOT/"src/assembly/parties.py",ROOT/"src/assembly/committees.py",
                  ROOT/"data/tokenizer_userdict.txt",ROOT/"data/member_party_events.csv",
                  ROOT/"data/member_elected_party.csv",ROOT/"data/party_lineage.csv",
                  ROOT/"data/committee_lineage.csv",ROOT/"data/api/members.csv"])
    h=hashlib.sha256()
    for path in files:
        h.update(str(path.relative_to(ROOT).as_posix()).encode()+b"\0")
        h.update(hashlib.sha256(path.read_text(encoding="utf-8").encode()).digest())
    return h.hexdigest()


def lock_test(out,work,plan,f1):
    check_final(f1,plan,environment())
    if (out/"summary.json").exists():
        raise FileExistsError("F2 already evaluated")
    with (work/"evaluation_started.json").open("x",encoding="utf-8") as f:
        json.dump({"flip":"F2","protocol":plan},f)


def write_results(out,summary):
    out.mkdir(parents=True,exist_ok=True)
    for key in ("rows","tests"):
        dest=out/(key+".csv")
        tmp=dest.with_suffix(".tmp")
        with tmp.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(summary[key][0]))
            writer.writeheader()
            writer.writerows(summary[key])
        tmp.replace(dest)
    save(out/"summary.json",summary)
    render(out/"summary.json")


def run(flip,workers):
    work=workdir(flip)
    out=ROOT/"results"/f"p2_{flip.lower()}"
    work.mkdir(parents=True,exist_ok=True)
    plan=protocol()
    versions=environment()
    with single_instance(work/".analysis.lock"):
        if flip=="F2":
            f1=read(ROOT/"results/p2_f1/summary.json")
            if (work/"evaluation_started.json").exists() or (out/"summary.json").exists():
                raise FileExistsError("F2 already started. Use saved outputs.")
            check_final(f1,plan,versions)
        source=prepare(flip)
        paths=materialize(flip,source,workers)
        spec=read(SPEC)
        audit=read(work/"windows.json")
        if flip=="F2":
            lock_test(out,work,plan,f1)
        rows=[]
        for i,(word,group) in enumerate(by_word(paths,spec["words"],work),1):
            for variant in variants(flip):
                rows.append(score_word(word,group,variant))
            if i%5==0:
                print("Completed",i,"words",flush=True)
        tests=[compare_rates(rows,v,s) for v in variants(flip) for s in ("analysis","core")]
        if protocol()!=plan:
            raise ValueError("Protocol changed since start")
        summary=dict(flip=flip,year=int(DATES[flip][2][:4]),team_commit=spec["source"],protocol=plan,
                     meeting_manifest=source["manifest"],meetings=source["meetings"],missing=source["missing"],
                     turns=source["counts"],windows=audit["counts"],checked_cells=audit["checked_cells"],
                     versions=versions,
                     gate=MIN_ACCURACY,folds=FOLDS,rows=rows,tests=tests)
        write_results(out,summary)
        print("Saved",out,tests[0],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--final-f2",action="store_true",
                    help="Run the team's one-time F2 comparison only after the F1 choices are frozen")
    args=ap.parse_args()
    keep_awake()
    run("F2" if args.final_f2 else "F1",args.workers)
