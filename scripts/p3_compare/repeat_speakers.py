"""Paired check of turnover transfer on speakers who used 책임 in both periods.

Keep the original fits, restrict only scoring, and draw the same speaker IDs
on both sides. No model selection or changes to the primary analysis.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from scripts.p3_compare.full_corpus import sha
from scripts.p3_compare.full_transfer import FIELDS, OUT, WORK, YEARS
from scripts.p3_compare.injection_corpus import records, save
from assembly.compare_contexts import BOOTSTRAPS, SEED, _grouped, _resample_auc, folds, predict


def paired(first, second):
    common = sorted(first.keys() & second.keys())
    y = np.array([k[-1] for k in common], dtype=int)
    counts = np.bincount(y, minlength=2)
    result = dict(speakers=len(common), conservative=int(counts[1]), democratic=int(counts[0]),
                  pre=None, post=None, post_minus_pre=None, ci95=None)
    if counts.min() == 0:
        return result
    x,z = [np.array([d[k] for k in common]) for d in (first,second)]
    a,b = float(roc_auc_score(y,x)),float(roc_auc_score(y,z))
    result.update(pre=a, post=b, post_minus_pre=b-a)
    if counts.min() >= 5:
        # _resample_auc restarts its fixed RNG. Each draw therefore uses
        # exactly the same members and multiplicities for both periods.
        delta = _resample_auc(y,z) - _resample_auc(y,x)
        result["ci95"] = np.quantile(delta,[.025,.975]).tolist()
    return result


def evaluate(rows, reference):
    labels = defaultdict(set)
    for r in rows:
        labels[r["speaker"]].add(r["camp"])
    pre,post = [[r for r in rows if r["period"]==p and len(labels[r["speaker"]])==1]
                for p in ("pre","post")]
    a,b = np.full(len(pre),np.nan),np.full(len(post),np.nan)
    for train,val,test in folds(pre,post):
        scores = predict([pre[i] for i in train],[pre[i] for i in val]+[post[i] for i in test],"logit")
        a[val],b[test] = scores[:len(val)],scores[len(val):]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Missing out-of-fold score")
    first,second = _grouped(pre,a),_grouped(post,b)
    for name,part in (("pre_unseen",first),("post_unseen",second)):
        score = roc_auc_score([k[-1] for k in part],list(part.values()))
        if abs(reference[name]["auc"]-score)>1e-10:
            raise ValueError("Different model or input")
    return paired(first,second)


def main():
    original = json.loads((OUT/"transfer.json").read_text(encoding="utf-8"))
    source = WORK/"contexts.jsonl.gz"
    if original["contexts_sha256"] != sha(source):
        raise ValueError("Context source changed")
    rows = [{k:r[k] for k in FIELDS} for r in records(source)]
    pilot = set()
    for year in YEARS:
        path = ROOT/f"dataset/pilot-{year}/meetings.json"
        pilot.update(k for k,v in json.loads(path.read_text(encoding="utf-8")).items() if v)
    results = {}
    for year in YEARS:
        results[year] = {}
        for name in ("all","outside_pilot"):
            subset = [r for r in rows if r["year"]==year and (name=="all" or r["conf"] not in pilot)]
            baseline = original["years"][str(year)][name]["models"]["logit"]
            results[year][name] = evaluate(subset,baseline)
            print(year,name,results[year][name],flush=True)
    save(OUT/"repeat_speakers.json",dict(years=results,seed=SEED,bootstrap=BOOTSTRAPS,
         contexts_sha256=original["contexts_sha256"]))


if __name__=="__main__":
    main()
