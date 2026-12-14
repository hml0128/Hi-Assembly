"""Run the offline injection benchmark once a reconciled full crawl is ready.

Run full_corpus.py --follow separately during the crawl. A completed stage is
reusable only when its inputs, code, options and outputs still match.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p1_collect.crawl_minutes import keep_awake, single_instance
from scripts.p3_compare.full_corpus import sha

HERE = Path(__file__).resolve().parent
WORK = ROOT/"dataset/injection_full"
OUT = ROOT/"results/injection_full"
UPSTREAM = ROOT/"results/full_corpus/status.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    temp.replace(path)


def ready(status):
    state = status.get("state")
    if state == "incomplete":
        raise RuntimeError("Full corpus incomplete. Check the crawl and parser status.")
    if state not in {"complete", "complete_with_unavailable"}:
        return False
    if (not status.get("published") or status.get("errors") or not status.get("output_sha256")
            or status.get("parsed_meetings") != status.get("downloaded_meetings")
            or status.get("parsed_meetings", 0) + len(status.get("unavailable_ids", []))
            != status.get("total_meetings")):
        raise ValueError("Full corpus is not reconciled")
    return True


def stages(device):
    yield "sample", "corpus", ["--samples-only"], [WORK/"sentences.jsonl.gz",WORK/"sample.json"]
    yield "tokenize", "corpus", ["--reuse-samples"], [WORK/"tokens.jsonl.gz",OUT/"corpus.json"]
    yield "prepare", "prepare", [], [WORK/"contexts.jsonl.gz",WORK/"panel.json",OUT/"sampling.json"]
    yield "encode", "lm", ["--device",device], [WORK/"base.npy",WORK/"tuned.npy", OUT/"lm.json"]
    yield "score", "evaluate", [], [OUT/"count_model.json",OUT/"summary.json",OUT/"scores.csv"]
    yield "audit", "audit", [], [OUT/"audit.json"]
    yield "report", "report", [], [OUT/"report.html"]


def signature(previous, script, args, sources):
    h = hashlib.sha256(json.dumps([previous, args, sys.version],sort_keys=True).encode())
    for path in [script,*sources]:
        h.update(sha(path).encode())
    return h.hexdigest()


def dependencies(label):
    if label in {"sample","tokenize","prepare"}:
        yield from sorted((ROOT/"src/assembly").glob("*.py"))
        yield HERE/"injection_corpus.py"
        yield from sorted((ROOT/"data/api").glob("*.csv"))
    if label in {"prepare","score"}:
        yield ROOT/"src/core/embed.py"
    if label == "encode":
        yield HERE/"fetch_klue.py"
        for model in ("klue-roberta-base", "klue-roberta-assembly-mini"):
            yield ROOT/"dataset/models"/model/"model.safetensors"
    if label == "score":
        yield HERE/"injection_stats.py"
        yield ROOT/"src/core/baselines.py"


def run(follow=False, device="cpu", interval=60):
    WORK.mkdir(parents=True,exist_ok=True)
    status = WORK/"pipeline.json"
    completed = []
    def update(phase, **kwargs):
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        write(status, dict(state=phase, completed=completed, updated_at=now, **kwargs))
        print(now, phase, kwargs, flush=True)

    with single_instance(WORK/".pipeline.lock"):
        phase = "waiting"
        update(phase)
        try:
            while not ready(source := read(UPSTREAM)):
                if not follow:
                    raise ValueError("Run with --follow to wait for full_corpus.py")
                time.sleep(interval)
            keep_awake()
            previous = source["output_sha256"]
            if sha(ROOT/"data/speeches.jsonl.gz") != previous:
                raise ValueError("Full corpus checksum mismatch")
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       HF_HOME=str(ROOT/"dataset/hf_cache"))
            for phase, module, args, outputs in stages(device):
                script = HERE/f"injection_{module}.py"
                update(phase)
                key = signature(previous, script, args, dependencies(phase))
                manifest = WORK/f"stage_{phase}.json"
                old = read(manifest)
                if (old.get("key") == key and all(f.exists() for f in outputs)
                        and old.get("outputs") == [sha(f) for f in outputs]):
                    previous = old
                    print("Verified existing", phase, flush=True)
                else:
                    subprocess.run([sys.executable, "-u", str(script), "--full", *args],
                                   check=True, cwd=ROOT, env=env)
                    previous = dict(key=key, outputs=[sha(f) for f in outputs])
                    write(manifest, previous)
                completed.append(phase)
        except Exception as exc:
            update("failed", stage=phase, error=str(exc))
            raise
        update("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = parser.parse_args()
    run(args.follow,args.device)
