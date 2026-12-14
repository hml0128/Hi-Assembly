"""Re-draw the 21st Assembly sample and compare every source against the published input."""

from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare.full_corpus import sha
from scripts.p3_compare.injection_corpus import folders, records, samples, save


def verify():
    work, out = folders(True)
    source = ROOT/"data/speeches.jsonl.gz"
    status = json.loads((ROOT/"results/full_corpus/status.json").read_text(encoding="utf-8"))
    if not status["published"] or sha(source)!=status.get("output_sha256"):
        raise ValueError("Mismatched input")
    saved = json.loads((work/"sample.json").read_text(encoding="utf-8"))
    n = saved["cap_per_camp"]
    counts = Counter()
    sample = work/"sentences.jsonl.gz"
    digest = sha(sample)
    checked = 0
    for x,y in zip_longest(records(sample),samples(source,n,counts)):
        if x!=y:
            raise ValueError(f"Sample mismatch at row {checked+1}")
        checked += 1
    if digest!=sha(sample) or dict(counts,cap_per_camp=n,source=source.name)!=saved:
        raise ValueError("Sample metadata mismatch")
    result = dict(verified_sentences=checked, mismatches=0, corpus_sha256=status["output_sha256"],
                  sample_sha256=digest, **saved)
    save(out/"corpus_verification.json",result)
    print(checked, "sentences verified", flush=True)


if __name__ == "__main__":
    verify()
