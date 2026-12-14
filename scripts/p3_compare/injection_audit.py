"""Independently audit the saved injection panel and scores without running models.

Reverse each recorded edit and compare the entire string to the masked,
unedited sentence. Only aggregate diagnostics are published, never source text.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare.injection_corpus import CAMPS, folders, records, save
from assembly.verified_nouns import coda

LEVELS = (.05, .10, .20, .35, .50)
TIERS = ("near", "random")
CONDITIONS = ("positive", "C1", "C2", "C3")
METRICS = ("tr", "ppmi", "freq", "base_prt", "base_apd", "tuned_prt", "tuned_apd")


class AuditError(ValueError):
    """Messages are fixed diagnostic codes, never values from the dataset."""


def check(ok, code):
    if not ok:
        raise AuditError(code)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def panel_plan(jobs, stats, report):
    n = stats["per_camp"]
    check(n > 0 and n % 20 == 0 and tuple(stats["levels"]) == LEVELS, "design")
    dev = set(stats["dev_targets"])
    refs, panel = {}, {}
    ranks = {t: [] for t in TIERS}
    seeds = Counter()
    for j in jobs:
        seed, target = j["seed"], j["target"]
        check(seed in range(4) and (seed, target) not in panel, "duplicate_or_unknown_seed_target")
        check((seed == 0) == (target in dev), "development_test_overlap")
        panel[seed, target] = j
        seeds[str(seed)] += 1
        groups = [(j["A"], CAMPS[0], None), (j["B"], CAMPS[1], None)]
        for tier in TIERS:
            item = j[tier]
            rank, donor = item["rank"], item["donor"]
            check(11 <= rank <= 50 if tier == "near" else 51 <= rank < stats["eligible_nouns"],
                  "donor_rank")
            check(target not in donor and donor not in target and coda(target) == coda(donor),
                  "ineligible_donor")
            ranks[tier].append(rank)
            groups.append((item["contexts"], CAMPS[1], donor))
        check(j["near"]["donor"] != j["random"]["donor"], "identical_donors")
        for ids, camp, donor in groups:
            check(len(ids) == (n if donor is None else n // 2), "group_size")
            spec = (target, camp, donor)
            for i in ids:
                check(refs.setdefault(i, spec) == spec, "conflicting_context_roles")
    check(set(seeds) == {"0", "1", "2", "3"} and seeds == stats["by_seed"], "seed_totals")
    test = {w for seed, w in panel if seed}
    check(len(test) == stats["unique_test_targets"], "test_targets")
    check(len(refs) == stats["n_contexts"] and n * len(jobs) == stats["verified_swaps"],
          "sample_totals")
    report.update(jobs_by_seed=dict(seeds), unique_test_targets=len(test), per_camp=n,
                  dev_test_target_overlap=0, duplicate_targets_within_seed=0,
                  donor_rank_range={t: [min(r), max(r)] for t, r in ranks.items()})
    return refs, panel


def verify_contexts(work, refs, report):
    # Retain one reconstructed sentence per used speech, never the complete corpus.
    originals, docs = {}, []
    edited = 0
    for i, r in enumerate(records(work / "contexts.jsonl.gz")):
        check(r["id"] == i and i in refs, "context_id")
        target, camp, donor = refs[i]
        text, a, b, idx = r["text"], r["start"], r["end"], r["index"]
        check(0 <= a < b <= len(text) and text[a:b] == r["word"] == target, "target_span")
        check(0 <= idx < len(r["tokens"]) and r["tokens"][idx] == target
              and r["tokens"].count(target) == 1 and text.count(target) == 1, "target_count")
        if donor is not None:
            text = text[:a] + donor + text[b:]
            check(text.count(donor) == 1 and target not in text, "donor_occurrence")
            edited += 1
        uid, stratum = r["source"], r["stratum"]
        expected = (camp, stratum, text)
        check(originals.setdefault(uid, expected) == expected, "source_conflict")
        docs.append((uid, stratum))
    check(len(docs) == len(refs), "missing_context")
    matched = set()
    for r in records(work / "sentences.jsonl.gz"):
        uid = r["id"]
        if uid in originals:
            check(uid not in matched, "duplicate_source")
            check(originals[uid] == (r["camp"], r["stratum"], r["text"]), "source_mismatch")
            matched.add(uid)
    check(len(matched) == len(originals), "missing_source")
    report.update(unique_sources=len(matched), unique_contexts=len(docs),
                  unchanged_natural_contexts=len(docs) - edited, single_swap_contexts=edited,
                  changes_outside_donor_span=0)
    return docs


def removals(panel, docs, n, report):
    counts = {}
    hist = {split: {p: Counter() for p in LEVELS} for split in ("dev", "test")}
    for key, j in panel.items():
        for group in (j["A"], j["B"], *(j[t]["contexts"] for t in TIERS)):
            check(len({docs[i][0] for i in group}) == len(group), "reused_source")
        sizes = Counter(docs[i][1] for i in j["B"])
        check(len(sizes) >= 2, "missing_c3_stratum")
        for p in LEVELS:
            k = round(n * p)
            for t in TIERS:
                ids = j["B"][k:] + j[t]["contexts"][:k]
                check(len({docs[i][0] for i in ids}) == n, "positive_source_count")
            removed = max(1, round(max(sizes.values()) * p))
            counts[key, p] = removed
            # One observation per job and level, shared by the two donor tiers.
            hist["test" if j["seed"] else "dev"][p][removed] += 1
    report.update(c3_removed_histogram=hist, natural_references=2*n*len(panel),
                  swap_references=n*len(panel), swaps_per_positive={p: round(p*n) for p in LEVELS})
    return counts


def verify_scores(path, panel, n, counts, report):
    seen, controls = set(), {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = int(row["seed"]), row["target"]
            t, p, cond = row["tier"], float(row["p"]), row["condition"]
            cell = key, t, p, cond
            check(key in panel and t in TIERS and p in LEVELS and cond in CONDITIONS, "unknown_score")
            check(cell not in seen, "duplicate_score")
            seen.add(cell)
            item = panel[key][t]
            check((row["donor"], int(row["rank"])) == (item["donor"], item["rank"]), "score_donor")
            k = round(p * n)
            removed = {"C2": k, "C3": counts[key, p]}.get(cond, 0)
            check(int(row["original_n"]) == n and int(row["actual_n"]) == n - removed
                  and int(row["replaced"]) == (k if cond == "positive" else 0), "score_counts")
            scores = tuple(float(row[m]) for m in METRICS)
            check(all(map(math.isfinite, scores)), "nonfinite_score")
            check(math.isclose(float(row["freq"]), math.log(n / (n - removed)), abs_tol=1e-12),
                  "frequency_score")
            if cond != "positive":
                control = key, cond, 0 if cond == "C1" else p
                check(controls.setdefault(control, scores) == scores, "inconsistent_control")
    required = len(panel) * len(TIERS) * len(LEVELS) * len(CONDITIONS)
    check(len(seen) == required, "incomplete_scores")
    report.update(score_rows=len(seen), expected_score_rows=required, finite_metrics=len(METRICS))


def audit(work, out):
    report = {"ok": False}
    try:
        stats = read(out / "sampling.json")
        refs, panel = panel_plan(read(work / "panel.json")["jobs"], stats, report)
        docs = verify_contexts(work, refs, report)
        meta = read(out / "lm.json")
        check(meta["n"] == meta["offset_verified"] == len(docs)
              and meta["source_sha256"] == digest(work / "contexts.jsonl.gz"), "lm_inputs")
        counts = removals(panel, docs, stats["per_camp"], report)
        verify_scores(out / "scores.csv", panel, stats["per_camp"], counts, report)
        report.update(ok=True, contexts_sha256=meta["source_sha256"],
                      scores_sha256=digest(out / "scores.csv"))
    except Exception as error:
        # Parsing errors may contain snippets of the original input.
        report["error"] = str(error) if isinstance(error, AuditError) else type(error).__name__
    save(out / "audit.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    result = audit(*folders(parser.parse_args().full))
    if not result["ok"]:
        raise SystemExit("Audit failed: " + result["error"])
    print("Audit passed")
