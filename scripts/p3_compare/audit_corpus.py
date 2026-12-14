"""Check saved HTML independently of the parser's speaker-header pattern."""

import gzip
import json
from pathlib import Path
import re
import sqlite3
import sys
from contextlib import closing

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.p3_compare.injection_corpus import save

HEADER = re.compile(rb'<div\s+id="spk_\d+"')


def inspect(raw, count):
    headers = len(HEADER.findall(raw))
    return dict(closed=raw.rstrip().endswith(b"</html>"), raw_headers=headers,
                parsed=count, replacement_chars=raw.decode("utf-8","replace").count("\ufffd"))


def main():
    index = ROOT/"dataset/full_corpus/index.sqlite"
    with closing(sqlite3.connect(index.as_uri()+"?mode=ro",uri=True)) as db:
        counts = {cid:json.loads(item)["speeches"] for cid,item in db.execute("SELECT cid,info FROM cache")}
    status = json.loads((ROOT/"results/full_corpus/status.json").read_text(encoding="utf-8"))
    if not counts or len(counts)!=status["parsed_meetings"] or sum(counts.values())!=status["speeches"]:
        raise ValueError("Incomplete parse index")
    exceptions = {}
    headers = 0
    replacements = 0
    for k,(cid,n) in enumerate(sorted(counts.items()),1):
        with gzip.open(ROOT/f"data/raw/{cid}.html.gz","rb") as f:
            audit = inspect(f.read(),n)
        headers += audit["raw_headers"]
        replacements += audit["replacement_chars"]
        if not audit["closed"] or audit["raw_headers"]!=n or audit["replacement_chars"]:
            exceptions[cid]=audit
        if k%1000==0:
            print(k, len(exceptions), flush=True)
    result=dict(meetings=len(counts), raw_headers=headers, parsed=sum(counts.values()),
                replacement_chars=replacements, exceptions=exceptions)
    save(ROOT/"results/full_corpus/source_audit.json",result)
    print(headers,sum(counts.values()),len(exceptions),flush=True)


if __name__=="__main__":
    main()
