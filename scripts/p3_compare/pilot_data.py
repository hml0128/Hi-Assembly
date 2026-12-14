"""Select meetings before reading their contents. Use the project's own crawler and parser."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p1_collect.parse_minutes import parse, RAW
from src.assembly.committees import committee_info


def select_meetings(rows, year):
    """All budget plenaries plus stratified samples of audits and National Assembly plenaries."""
    groups = defaultdict(list)
    for r in rows:
        if not f"{year-1}-05-10" <= r["DATE"] < f"{year+1}-05-10":
            continue
        kind = r["CLASS"]
        if kind not in ("국정감사 회의록", "국회본회의") and not (
                kind == "예산결산특별위원회" and r["COMM"] == kind):
            continue
        pre = r["DATE"] < f"{year}-05-10"
        stratum = committee_info(r["COMM"])["stratum"]
        groups[pre, kind, stratum].append(r)
    chosen = []
    for (_, kind, _), group in sorted(groups.items()):
        limit = {"국정감사 회의록": 2, "국회본회의": 12}.get(kind, len(group))
        chosen.extend(sorted(group, key=lambda r: hashlib.sha256(
            ("hi-pilot-1/" + r["CONFER_NUM"]).encode()).digest())[:limit])
    return chosen


def build(rows, folder):
    """Use a separate file; never replace the team's sample or full corpus."""
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / "speeches.jsonl.gz"
    temp = dst.with_suffix(".tmp")
    stats = {}
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as out:
        for r in rows:
            cid = r["CONFER_NUM"]
            raw = RAW / f"{cid}.html.gz"
            if not raw.exists():
                stats[cid] = None
                continue
            with gzip.open(raw, "rt", encoding="utf-8", errors="replace") as src:
                speeches = parse(src.read())
            stats[cid] = len(speeches)
            for seq, speech in enumerate(speeches):
                entry = dict(conf=cid, dae=r["DAE"], date=r["DATE"], kind=r["CLASS"],
                             comm=r["COMM"], seq=seq, **speech)
                out.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if not any(stats.values()):
        raise SystemExit("No speeches found. Run with --download first.")
    temp.replace(dst)
    (folder / "meetings.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"{folder}: {sum(bool(v) for v in stats.values())}/{len(stats)} meetings, "
          f"{sum(v or 0 for v in stats.values())} speeches", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", type=int, choices=(2017, 2022), nargs="+", default=[2017])
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()
    with (ROOT / "data/api/meetings.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for year in args.years:
        chosen = select_meetings(rows, year)
        print(year, len(chosen), "selected", flush=True)
        if args.list_only:
            continue
        folder = ROOT / "dataset" / f"pilot-{year}"
        if args.download:
            ids = ",".join(r["CONFER_NUM"] for r in chosen)
            subprocess.run([sys.executable, str(ROOT / "scripts/p1_collect/crawl_minutes.py"),
                            "--ids", ids], check=True)
        build(chosen, folder)


if __name__ == "__main__":
    main()
