"""Prepare matched contexts, then run the same fixed comparisons for each year."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly.compare_contexts import (BOOTSTRAPS, CAMPS, SEED, compare, key,
                                       one_per_speech, period)
from assembly.context_data import iter_contexts, iter_controls, iter_exposures, screen_fairness
from assembly.stance_features import CUE_TERMS, split_cues

TERMS = ("공정", "책임", "예산")
WINDOW = 12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def prepare(path, year, folder):
    folder.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    counts = Counter((period(r["date"], year), r["camp"]) for r in iter_exposures(path))
    print(f"Joined {sum(counts.values()):,} eligible speeches", flush=True)
    contexts = [r for r in iter_contexts(path, TERMS, window=WINDOW) if period(r["date"], year)]
    save_jsonl(folder / "contexts.jsonl.gz", contexts)
    print(f"Extracted {len(contexts):,} contexts in {time.perf_counter()-start:.1f}s", flush=True)
    save_jsonl(folder / "controls.jsonl.gz",
               iter_controls(path, contexts, TERMS, window=WINDOW))
    metadata = {"year": year, "speech_sha256": digest(path),
                "speeches": {p: {c: counts[p, c] for c in CAMPS} for p in ("pre", "post")},
                "terms": TERMS, "window": WINDOW, "cues": sorted(CUE_TERMS),
                "versions": {p: version(p) for p in
                             ("kiwipiepy", "kiwipiepy_model", "numpy", "scikit-learn")},
                "seconds_prepare": round(time.perf_counter() - start, 2)}
    (folder / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(f'Prepared controls in {metadata["seconds_prepare"]:.1f}s total', flush=True)


def counts(rows, totals):
    out = {}
    for c in CAMPS:
        selected = [r for r in rows if r["camp"] == c]
        mentions = sum(r["mentions"] for r in selected)
        out[c] = {"exposures": totals[c], "speeches": len(selected), "mentions": mentions,
                  "speakers": len({r["speaker"] for r in selected}),
                  "meetings": len({r["conf"] for r in selected}),
                  "speeches_with_cues": sum(bool(split_cues(r["tokens"])[0]) for r in selected),
                  "mentions_per_1000_speeches": 1000 * mentions / totals[c] if totals[c] else None}
    return out


def evaluate(folder, year, out, path=None):
    from assembly.context_distances import context_distances

    start = time.perf_counter()
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if (year != metadata["year"] or metadata["cues"] != sorted(CUE_TERMS)
            or metadata["terms"] != list(TERMS) or metadata["window"] != WINDOW):
        raise ValueError("Prepared contexts use a different configuration")
    manifest = folder / "meetings.json"
    if manifest.exists():
        meetings = json.loads(manifest.read_text(encoding="utf-8"))
        metadata["selected_meetings"] = len(meetings)
        metadata["parsed_meetings"] = sum(bool(n) for n in meetings.values())
        metadata["unavailable"] = [cid for cid, n in meetings.items() if not n]
        metadata["parsed_speeches"] = sum(n or 0 for n in meetings.values())
    screened, audit = screen_fairness(path or folder / "speeches.jsonl.gz",
                                      load_jsonl(folder / "contexts.jsonl.gz"))
    metadata["fairness_screen"] = audit
    save_jsonl(folder / "contexts_screened.jsonl.gz", screened)
    rows = one_per_speech(screened)
    controls = {key(r): r for r in load_jsonl(folder / "controls.jsonl.gz")}
    result = {"metadata": metadata, "seed": SEED, "bootstrap": BOOTSTRAPS, "terms": {}}
    for term in TERMS:
        pre, post = [[r for r in rows if r["term"] == term and period(r["date"], year) == p]
                     for p in ("pre", "post")]
        cells = {p: counts(a, metadata["speeches"][p]) for p, a in (("pre", pre), ("post", post))}
        gate = all(v["mentions"] >= 100 and v["speakers"] >= 30
                   for t in cells.values() for v in t.values())
        detail = compare(pre, post, controls)
        result["terms"][term] = {"cells": cells, "provisional_gate": gate, **detail,
                                  "distances": context_distances(pre, post)}
        summary = detail["models"].get("logit", {})
        print(year, term, "pilot gate", gate, {p: v["auc"] for p, v in summary.items()}, flush=True)
    result["seconds_analysis"] = round(time.perf_counter() - start, 2)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{year}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                  allow_nan=False) + "\n", encoding="utf-8")
    with (out / f"{year}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "term", "gate", "model", "split", "n_speakers", "n_speeches",
                         "auc", "auc_lower", "auc_upper", "balanced_accuracy", "accuracy",
                         "within_meeting_auc", "n_meetings_both_camps"])
        for term, detail in result["terms"].items():
            for name, splits in detail["models"].items():
                for part, m in splits.items():
                    writer.writerow([year, term, detail["provisional_gate"], name, part,
                                     m["speakers"], m["speeches"], m["auc"], *(m["ci95"] or ("", "")),
                                     m["balanced_accuracy"], m["accuracy"], m["within_meeting_auc"],
                                     m["meetings_both_camps"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year", type=int, choices=(2017, 2022), default=2017)
    p.add_argument("--work-dir", type=Path)
    p.add_argument("--speeches", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "results/context_pilot")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--from-cache", action="store_true")
    args = p.parse_args()
    folder = args.work_dir or ROOT / "dataset" / f"pilot-{args.year}"
    path = args.speeches or folder / "speeches.jsonl.gz"
    if args.speeches and (not args.work_dir or args.out == ROOT / "results/context_pilot"):
        p.error("For custom inputs, specify --work-dir and a separate --out")
    if not args.from_cache:
        prepare(path, args.year, folder)
    else:
        saved = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if digest(path) != saved["speech_sha256"]:
            p.error("Speeches changed since the cache was created. Re-run without --from-cache.")
    if not args.prepare_only:
        evaluate(folder, args.year, args.out, path)


if __name__ == "__main__":
    main()
