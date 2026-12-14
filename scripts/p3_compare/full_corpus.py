"""Incrementally parse the full corpus as the separate downloader commits files.

Run the project's full crawl with its stdout logged to logs/full_crawl_latest.log.
Run this program with --follow, or --once for a snapshot. Only a completed crawl
whose counts and failure list reconcile can publish data/speeches.jsonl.gz.
The parser never contacts the network or changes the downloader's logs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing, contextmanager
import csv
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p1_collect.crawl_minutes import single_instance
from scripts.p1_collect.parse_minutes import parse
from src.assembly.parties import is_member_speech

HEADER = re.compile(r"(\d+) meetings, (\d+) already saved, (\d+) left, fetching (\d+) now")
DONE = re.compile(r"DONE ok=(\d+) fail=(\d+)\b")
PERMANENT = re.compile(r"HTTPError: HTTP Error (400|404)\b")


@contextmanager
def staging(path):
    """Leave no visible partial inputs, including on Ctrl+C."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                     suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
    finally:
        tmp.unlink(missing_ok=True)


def publish(tmp, dest):
    # Atomic and fails if another program created this path in the meantime.
    if os.name == "nt":
        tmp.rename(dest)
    else:
        os.link(tmp, dest)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp(path):
    s = path.stat()
    return [s.st_size, s.st_mtime_ns]


def _log(path):
    if not path.is_file():
        return ""
    raw = path.read_bytes()
    return raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig",
                      errors="replace").strip()


def completed_log(logs, state, total):
    """Only call while holding the *released* crawler lock."""
    lines = _log(logs / "full_crawl_latest.log").splitlines()
    if not lines or not (done := DONE.match(lines[-1])):
        return False
    header = HEADER.fullmatch(lines[0])
    if not header or any("interrupted;" in line for line in lines):
        state["errors"].append("incomplete or interrupted downloader log")
        return True
    expected, saved, left, fetching = map(int, header.groups())
    ok, failed = map(int, done.groups())
    if (expected != total or saved + left != total or fetching != left
            or ok + failed != left or saved + ok != state["downloaded_meetings"]):
        state["errors"].append("downloader totals do not match the full manifest")
    path = logs / "crawl_failed.txt"
    failures = {}
    if not path.is_file():
        state["errors"].append("missing crawl_failed.txt")
    for row in _log(path).splitlines():
        cid, _, detail = row.partition("\t")
        if cid in failures or not cid.isdecimal() or not detail:
            state["errors"].append("malformed or duplicate failed id")
            continue
        failures[cid] = detail
    if len(failures) != failed or set(failures) != set(state["missing_ids"]):
        state["errors"].append("download failures do not account for missing IDs")
    state["failed_downloads"] = failures
    state["unavailable_ids"] = sorted(k for k, v in failures.items() if PERMANENT.match(v))
    if len(failures) != len(state["unavailable_ids"]):
        state["errors"].append("retryable download failures remain")
    return True


def make_chunk(raw, dest, meta, db):
    """One immutable, independently readable gzip member per meeting.

    Commit the tiny manifest entry first. A crash just before rename only
    requires reparsing the unfinished meeting, never overwriting an old chunk.
    """
    cid = meta["conf"]
    info = {"source": stamp(raw), "meta": meta}
    if raw.stat().st_size == 0:
        return {**info, "error": "empty file"}
    with gzip.open(raw, "rt", encoding="utf-8", errors="replace") as f:
        page = f.read()
    # A complete gzip can contain an HTTP response cut off mid-speech.
    if "<html" in page.lower() and not page.rstrip().lower().endswith("</html>"):
        return {**info, "error": "truncated HTML"}
    speeches = parse(page)
    if not speeches:
        return {**info, "error": "no speaker blocks"}
    with staging(dest) as tmp:
        with gzip.open(tmp, "wt", encoding="utf-8") as out:
            for seq, speech in enumerate(speeches):
                out.write(json.dumps({**meta, "seq": seq, **speech}, ensure_ascii=False) + "\n")
        info.update(chunk=stamp(tmp), digest=sha(tmp), source_hash=sha(raw),
                    speeches=len(speeches), member_speeches=sum(map(is_member_speech, speeches)),
                    chars=sum(len(s["text"]) for s in speeches))
        with db:
            db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (cid, json.dumps(info)))
        publish(tmp, dest)
    return info


def collect(root, metadata, cache, db):
    raw = root / "data/raw"
    chunks = root / "dataset/full_corpus/chunks"
    # scandir caches stat data on Windows; no per-file opening for old chunks.
    with os.scandir(raw) as entries:
        present = {e.name[:-8]: [e.stat().st_size, e.stat().st_mtime_ns]
                   for e in entries if e.name.endswith(".html.gz") and e.is_file()}
    with os.scandir(chunks) as entries:
        existing = {e.name[:-9]: [e.stat().st_size, e.stat().st_mtime_ns]
                    for e in entries if e.name.endswith(".jsonl.gz") and e.is_file()}
    found = sorted(metadata.keys() & present.keys())
    bad, good = {}, {}
    for cid in found:
        item = cache.get(cid)
        fresh = item and item["source"] == present[cid] and item["meta"] == metadata[cid]
        if cid in existing:
            if not fresh or item.get("chunk") != existing[cid]:
                bad[cid] = "unrecognized or changed chunk/source, preserved for inspection"
                continue
        elif not fresh or not item.get("error"):
            try:
                item = make_chunk(raw / f"{cid}.html.gz", chunks / f"{cid}.jsonl.gz",
                                  metadata[cid], db)
            except (gzip.BadGzipFile, EOFError, zlib.error, ValueError, IndexError) as exc:
                item = {"source": present[cid], "meta": metadata[cid],
                        "error": f"{type(exc).__name__}: {str(exc)[:120]}"}
            cache[cid] = item
        if item.get("error"):
            bad[cid] = item["error"]
        else:
            good[cid] = item
    summary = dict(total_meetings=len(metadata), downloaded_meetings=len(found),
                   parsed_meetings=len(good), missing_ids=sorted(metadata.keys()-present.keys()),
                   unknown_ids=sorted(present.keys()-metadata.keys()), parse_failures=bad,
                   empty_ids=[k for k, v in bad.items() if v in ("empty file", "no speaker blocks")],
                   failed_downloads={}, unavailable_ids=[], errors=[])
    for field in ("speeches", "member_speeches", "chars"):
        summary[field] = sum(item[field] for item in good.values())
    return summary, good


def merge(root, good, state):
    """Use manifest order by ID, just as parse_minutes does, and one gzip stream."""
    dst = root / "data/speeches.jsonl.gz"
    chunks = root / "dataset/full_corpus/chunks"
    with staging(dst) as tmp:
        with tmp.open("wb") as dest, gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0) as out:
            for cid, info in sorted(good.items()):
                part = chunks / f"{cid}.jsonl.gz"
                if (sha(part) != info["digest"] or
                        sha(root / f"data/raw/{cid}.html.gz") != info["source_hash"]):
                    raise ValueError(f"input changed for {cid}")
                with gzip.open(part, "rb") as f:
                    shutil.copyfileobj(f, out, length=256 * 1024)
        digest = sha(tmp)
        if dst.exists():
            if sha(dst) != digest:
                raise FileExistsError("existing data/speeches.jsonl.gz differs; left untouched")
        else:
            publish(tmp, dst)
        state["output_sha256"] = digest


def save(path, state, phase):
    state.update(state=phase, updated_at=datetime.now().astimezone().isoformat(timespec="seconds"))
    with staging(path) as tmp:
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)
    print(f"{phase}: {state['downloaded_meetings']}/{state['total_meetings']} downloaded, "
          f"{state['parsed_meetings']} parsed, {state['speeches']} speeches, "
          f"{state['member_speeches']} member speeches", flush=True)


def run(root=ROOT, follow=False, interval=20):
    work = root / "dataset/full_corpus"
    raw = root / "data/raw"
    status = root / "results/full_corpus/status.json"
    for folder in (work / "chunks", raw, status.parent):
        folder.mkdir(exist_ok=True, parents=True)
    with (root / "data/api/meetings.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(r["CONFER_NUM"] for r in rows)
    duplicates = sorted(k for k, n in counts.items() if n > 1)
    metadata = {r["CONFER_NUM"]: dict(conf=r["CONFER_NUM"], dae=r["DAE"], date=r["DATE"],
                                      kind=r["CLASS"], comm=r["COMM"]) for r in rows}
    if not metadata or any(not re.fullmatch("[0-9]+", k) for k in metadata):
        raise ValueError("invalid meeting manifest")
    with single_instance(work / ".parser.lock"), closing(sqlite3.connect(work / "index.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS cache (cid TEXT PRIMARY KEY, info TEXT NOT NULL)")
        cache = {cid: json.loads(info) for cid, info in db.execute("SELECT cid,info FROM cache")}
        while True:
            state, good = collect(root, metadata, cache, db)
            state.update(duplicate_ids=duplicates, published=False)
            if duplicates or state["parse_failures"]:
                state["errors"].append("duplicate meeting IDs or parsing errors")
            try:
                lock = single_instance(raw / ".crawl.lock")
            except SystemExit:
                lock = None
            if lock:
                with lock:
                    if "\nDONE " in _log(root / "logs/full_crawl_latest.log"):
                        # The downloader may have finished mid-scan. Reconcile
                        # the final immutable snapshot while holding its lock.
                        state, good = collect(root, metadata, cache, db)
                        state.update(duplicate_ids=duplicates, published=False)
                    if completed_log(root / "logs", state, len(metadata)):
                        if duplicates or state["parse_failures"] or not good:
                            state["errors"].append("duplicate, failed or no parsed meetings")
                        if not state["errors"]:
                            save(status, state, "merging")
                            try:
                                merge(root, good, state)
                            except (OSError, EOFError, zlib.error, ValueError) as exc:
                                state["errors"].append(str(exc))
                        if state["errors"]:
                            save(status, state, "incomplete")
                        else:
                            state["published"] = True
                            save(status, state, "complete_with_unavailable" if state["missing_ids"]
                                 else "complete")
                        return state
            save(status, state, "collecting" if not lock else "waiting_for_done")
            if not follow:
                return state
            time.sleep(interval)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--follow", action="store_true")
    mode.add_argument("--once", action="store_true", help="one snapshot (default)")
    p.add_argument("--interval", type=float, default=20)
    args = p.parse_args()
    if args.interval <= 0:
        p.error("use a positive polling interval")
    state = run(follow=args.follow, interval=args.interval)
    return 2 if state["state"] == "incomplete" else 0


if __name__ == "__main__":
    sys.exit(main())
