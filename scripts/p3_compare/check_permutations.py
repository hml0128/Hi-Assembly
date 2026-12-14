"""Supplement the saved logit AUCs with a fixed-split, speaker permutation check."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare.run_comparison import load_jsonl, one_per_speech, period
from assembly.context_permutation import randomization_check


def adjust(tests):
    """Holm step-down adjustment across both directions and the three words per election."""
    running = 0.0
    for i, test in enumerate(sorted(tests, key=lambda t: t["p"])):
        running = max(running, test["p"] * (len(tests) - i))
        test["p_holm"] = min(1., running)


def run(year, directory, out):
    summary = json.loads((out / f"{year}.json").read_text(encoding="utf-8"))
    rows = one_per_speech(load_jsonl(directory / "contexts_screened.jsonl.gz"))
    results, tests = {}, []
    for term, data in summary["terms"].items():
        pre, post = [[r for r in rows if r["term"] == term and period(r["date"], year) == p]
                     for p in ("pre", "post")]
        res = randomization_check(pre, post)
        results[term] = res
        for part in ("pre_unseen", "post_unseen"):
            if part in res:
                if abs(res[part]["auc"] - data["models"]["logit"][part]["auc"]) > 1e-10:
                    raise ValueError("Logit AUC is different from saved run; check inputs and settings.")
                tests.append(res[part])
        print(term, res, flush=True)
    adjust(tests)
    (out / f"{year}_permutations.json").write_text(json.dumps(results, ensure_ascii=False,
        indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year", type=int, choices=(2017, 2022), required=True)
    ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results/context_pilot")
    args = ap.parse_args()
    run(args.year, args.work_dir or ROOT / "dataset" / f"pilot-{args.year}", args.out)
