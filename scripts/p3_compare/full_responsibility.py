"""Incremental first-mention 책임 contexts and an all-date single-bill index.

Read the immutable full_corpus chunks locally. Each in-window meeting requires
one speaker-join pass, and Kiwi runs only on candidate turns, one worker at a
time. The all-date bill catalog includes meetings outside both study windows.
No final output is published before full_corpus confirms its own publication.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from assembly.agenda_sections import bill_sections
from assembly.committees import committee_info
from assembly.context_data import _CAMPS, _masked_text
from assembly.masking import PARTY, RULING
from assembly.parties import PartyResolver, SpeakerJoin, is_member_speech
from assembly.stance_features import StanceTokenizer
from assembly.tokenizer import MASK_RE, NOUNS
from scripts.p1_collect.crawl_minutes import single_instance
from scripts.p3_compare.agenda_data import TERM, fragment, issue, member_pattern, read_csv
from scripts.p3_compare.full_corpus import publish, sha, staging, stamp

YEARS = (2017, 2022)
WINDOW = 12
VERSION = 1


def study_period(day):
    for year in YEARS:
        if f"{year-1}-05-10" <= day < f"{year+1}-05-10":
            return year, ("pre" if day < f"{year}-05-10" else "post")
    return None, None


def previous_pairs(root):
    """Use the same speech exclusion as agenda_data, flag newer pilot pairs separately."""
    first, second = set(), set()
    path = root / "dataset/pilot-2017/responsibility/private_key.csv"
    if path.exists():
        for row in read_csv(path):
            first.update((row["conf_"+s], int(row["seq_"+s])) for s in "AB")
    path = root / "dataset/agenda_pilot/pair_key.csv"
    if path.exists():
        for row in read_csv(path):
            for s in "AB":
                cid, seq, _ = row["uid_"+s].split(":")
                second.add((cid, int(seq)))
    return first, second


def analyze(text, tokenizer):
    """Single-tokenization equivalent of StanceTokenizer(text) plus noun spans."""
    words, positions = [], []
    start = 0
    for part in MASK_RE.split(text):
        if MASK_RE.fullmatch(part):
            words.append(part)
        elif part:
            tokens = tokenizer.kiwi.tokenize(part)
            words.extend(tokenizer._morphs(tokens))
            prior = ""
            for t in tokens:
                tag = t.tag.split("-")[0]
                if t.form == TERM and tag in NOUNS and prior != "XPN":
                    positions.append(start+t.start if part[t.start:t.end] == TERM else None)
                prior = tag
        start += len(part)
    indices = [i for i, word in enumerate(words) if word == TERM]
    if len(indices) != len(positions):
        raise ValueError("Kiwi span alignment failed")
    return words, indices, positions


def candidates(source, cid, date, resolver):
    """Keep only candidate texts in memory while learning IDs from ALL speakers."""
    pending = []

    def members():
        n = 0
        with gzip.open(source, "rt", encoding="utf-8") as f:
            for seq, line in enumerate(f):
                s = json.loads(line)
                n += 1
                if str(s["conf"]) != cid or s["date"] != date or s["seq"] != seq:
                    raise ValueError("meeting, date or sequence mismatch")
                if is_member_speech(s):
                    if TERM in (s.get("text") or ""):
                        pending.append(s)
                    yield s
        if not n:
            raise ValueError("empty upstream meeting")

    join = SpeakerJoin(resolver)
    join.learn(members())
    camps = {}
    for s in pending:
        speaker, _ = join.member(s)
        if speaker is None:
            continue
        if speaker not in camps:
            camps[speaker] = _CAMPS.get(resolver.party_on(speaker, s["dae"], date, main=True))
        if camps[speaker]:
            yield s, speaker, camps[speaker]


class Extractor:
    def __init__(self, root):
        self.resolver = PartyResolver(root / "data")
        self.excluded = {name for name, _ in self.resolver.by_name} | {TERM, PARTY, RULING}
        names = [r["name"] for r in self.resolver.members if r["dae"] == "21"]
        self.names = member_pattern(names + ["윤석열", "한덕수", "한동훈", "이재명", "김건희"])
        self.first, self.second = previous_pairs(root)
        labels = json.dumps([VERSION, sorted(self.first), sorted(self.second)])
        self.signature = hashlib.sha256(labels.encode()).hexdigest()
        self.tokenizer = None

    def extract(self, source, cid, date, sections):
        year, period = study_period(date)
        if not year:
            return
        for s, speaker, camp in candidates(source, cid, date, self.resolver):
            if self.tokenizer is None:
                self.tokenizer = StanceTokenizer(num_workers=1)
            text = _masked_text(s["text"], date)
            words, idx, pos = analyze(text, self.tokenizer)
            if not idx:
                continue
            # Mask substitutions can change offsets. Map all literal surface
            # forms by ordinal, including uncounted compounds such as 무책임.
            original = [m.start() for m in re.finditer(TERM, s["text"])]
            masked = [m.start() for m in re.finditer(TERM, text)]
            reverse = dict(zip(masked, original)) if len(original) == len(masked) else {}
            raw_pos = [reverse.get(p) for p in pos]
            seq = s["seq"]
            section = sections.get(seq)
            title = kind = identifier = None
            if section:
                title, kind = section.title, "bill"
                identifier = section.bill_number or section.bill_id
            elif len(idx) == len(masked) == 1 and pos[0] is not None:
                title = issue(cid, text[max(0, pos[0]-80):pos[0]+82])
                if title:
                    kind = "fixed" if title == "치매 국가책임제" else "issue"
                    identifier = title

            def occurrence(i, offset, raw_offset):
                nearby = words[max(0, i-WINDOW):i] + words[i+1:i+1+WINDOW]
                return dict(uid=f"{cid}:{seq}:{i}", index=i,
                            tokens=[t for t in nearby if t not in self.excluded],
                            char_offset=offset, raw_char_offset=raw_offset,
                            text=fragment(text, offset, self.names) if offset is not None else None)

            old = (cid, seq) in self.first
            prior = (cid, seq) in self.second
            first = occurrence(idx[0], pos[0], raw_pos[0])
            # Keep the first mention as the classification unit. For a bill
            # preserve the other occurrences needed by the pilot's LM comparison.
            other = [occurrence(i, p, r) for i,p,r in zip(idx[1:], pos[1:], raw_pos[1:])] if section else []
            yield dict(conf=cid, seq=seq, date=date, dae=s["dae"], year=year, period=period,
                       speaker=speaker, camp=camp, kind=s["kind"], comm=s["comm"],
                       stratum=committee_info(s["comm"], date)["stratum"], term=TERM,
                       total_tokens=len(words), mentions=len(idx), count=len(idx), indices=idx,
                       char_offsets=pos, raw_char_offsets=raw_pos, **first,
                       type=kind, title=title, group=f"{cid}/{identifier}" if identifier else None,
                       bill_key=section.key if section else None,
                       bill_id=section.bill_id if section else None,
                       bill_number=section.bill_number if section else None,
                       other_bill_occurrences=other, previous_review=old, previous_agenda=prior,
                       candidate=bool(kind and not old and first["text"] is not None))


def inventory(folder, suffix):
    if not folder.exists():
        return {}
    with os.scandir(folder) as entries:
        return {entry.name[:-len(suffix)]: [entry.stat().st_size, entry.stat().st_mtime_ns]
                for entry in entries if entry.name.endswith(suffix) and entry.is_file()}


def snapshot(work, cid, date, src, raw, signature, engine, db):
    target = work / "chunks" / f"{cid}.jsonl.gz"
    catalog = work / "bills" / f"{cid}.json"
    with gzip.open(raw, "rt", encoding="utf-8", errors="replace") as f:
        sections = bill_sections(f.read(), cid)
    year, period = study_period(date)
    bills = [dict(**asdict(b), key=b.key, date=date, year=year, period=period)
             for b in sorted(set(sections.values()), key=lambda b: b.start_seq)]
    rows = list(engine.extract(src, cid, date, sections))
    with staging(target) as t, staging(catalog) as b:
        with t.open("wb") as bf, gzip.GzipFile(fileobj=bf, filename="", mode="wb", mtime=0) as f:
            for row in rows:
                f.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        b.write_text(json.dumps(bills, ensure_ascii=False) + "\n", encoding="utf-8")
        info = dict(input=signature, speeches=len(rows), mentions=sum(r["mentions"] for r in rows),
                    candidates=sum(r["candidate"] for r in rows), bills=len(bills),
                    unresolved=sum(r["char_offsets"].count(None) for r in rows),
                    in_window=int(bool(year)))
        for destination, tmp, label in [(target, t, "contexts"), (catalog, b, "bills_file")]:
            info[label] = sha(tmp)
            if destination.exists() and sha(destination) != info[label]:
                raise ValueError(f"Existing {destination.name} differs, preserved")
            info[label+"_stamp"] = stamp(destination if destination.exists() else tmp)
        with db:
            db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (cid, json.dumps(info)))
        for dest, tmp in [(target, t), (catalog, b)]:
            if not dest.exists():
                publish(tmp, dest)
    return info


def collect(root, dates, work, cache, failed, engine, db):
    source = root / "dataset/full_corpus/chunks"
    raws = root / "data/raw"
    srcs = inventory(source, ".jsonl.gz")
    html = inventory(raws, ".html.gz")
    chunks = inventory(work / "chunks", ".jsonl.gz")
    bills = inventory(work / "bills", ".json")
    errors, good = {}, {}
    for cid in sorted(dates.keys() & srcs.keys()):
        signature = [engine.signature, dates[cid], srcs[cid], html.get(cid)]
        item = cache.get(cid)
        if cid not in html:
            errors[cid] = "missing source HTML"
            continue
        if item and item["input"] != signature:
            errors[cid] = "source or settings changed, preserved"
            continue
        if item and cid in chunks and cid in bills:
            if (item["contexts_stamp"] != chunks[cid] or item["bills_file_stamp"] != bills[cid]):
                errors[cid] = "changed output, preserved"
                continue
        elif failed.get(cid, (None,))[0] == signature:
            errors[cid] = failed[cid][1]
            continue
        else:
            try:
                item = snapshot(work, cid, dates[cid], source / f"{cid}.jsonl.gz",
                                raws / f"{cid}.html.gz", signature, engine, db)
            except (ValueError, KeyError, IndexError, OSError, EOFError, zlib.error) as exc:
                errors[cid] = f"{type(exc).__name__}: {str(exc)[:120]}"
                failed[cid] = signature, errors[cid]
                continue
            cache[cid] = item
        good[cid] = item
    state = dict(total_meetings=len(dates), available_meetings=len(srcs.keys() & dates.keys()),
                 processed_meetings=len(good), failures=errors, errors=[], published=False)
    for key in ("in_window", "speeches", "mentions", "candidates", "bills", "unresolved"):
        state[key] = sum(info[key] for info in good.values())
    return state, good


def merge(work, report, good, state):
    """Commit deterministic data files before publishing their summary."""
    target = work / "contexts.jsonl.gz"
    catalog = work / "bills.jsonl.gz"
    cells = defaultdict(lambda: dict(speeches=0, mentions=0, speakers=set(), meetings=set()))
    groups = defaultdict(set)
    counts = Counter()
    with staging(target) as t, staging(catalog) as b, staging(report) as s:
        with (t.open("wb") as tf, b.open("wb") as bf,
              gzip.GzipFile(filename="", fileobj=tf, mode="wb", mtime=0) as contexts,
              gzip.GzipFile(filename="", fileobj=bf, mode="wb", mtime=0) as bills):
            for cid, info in sorted(good.items()):
                part = work / "chunks" / f"{cid}.jsonl.gz"
                items = work / "bills" / f"{cid}.json"
                if sha(part) != info["contexts"] or sha(items) != info["bills_file"]:
                    raise ValueError(f"changed cache for {cid}")
                for item in json.loads(items.read_text(encoding="utf-8")):
                    bills.write((json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8"))
                    counts["bills"] += 1
                with gzip.open(part, "rb") as f:
                    for line in f:
                        r = json.loads(line)
                        contexts.write(line)
                        counts.update(speeches=1, mentions=r["mentions"])
                        cell = cells[r["year"], r["period"], r["camp"]]
                        cell["speeches"] += 1
                        cell["mentions"] += r["mentions"]
                        cell["speakers"].add(r["speaker"])
                        cell["meetings"].add(cid)
                        if r["candidate"]:
                            groups[r["type"], r["group"]].add(r["camp"])
        if any(counts[k] != state[k] for k in ("speeches", "mentions", "bills")):
            raise ValueError("cache totals mismatch")
        by_cell = [dict(year=y, period=p, camp=c, speeches=v["speeches"], mentions=v["mentions"],
                        speakers=len(v["speakers"]), meetings=len(v["meetings"]))
                   for (y, p, c), v in sorted(cells.items())]
        both = Counter(k for (k, _), camps in groups.items() if len(camps) == 2)
        digests = dict(contexts_sha256=sha(t), bills_sha256=sha(b))
        summary = {**state, **digests, "published": True, "by_cell": by_cell,
                   "groups_with_both_camps": both}
        s.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        files = [(t, target), (b, catalog), (s, report)]
        for tmp, dst in files:
            if dst.exists() and sha(tmp) != sha(dst):
                raise FileExistsError(f"{dst.name} differs, preserved")
        for tmp, dst in files:
            if not dst.exists():
                publish(tmp, dst)
    state.update(digests, published=True)


def save(path, state, phase):
    data = dict(state, state=phase, updated_at=datetime.now().astimezone().isoformat(timespec="seconds"))
    with staging(path) as tmp:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)
    print(f"{phase}: {state['processed_meetings']}/{state['total_meetings']} meetings, "
          f"{state['speeches']} speeches, {state['mentions']} mentions, "
          f"{state['candidates']} candidate speeches, {len(state['failures'])} failures", flush=True)
    return data


def run(root=ROOT, follow=False, interval=60, engine=None):
    work = root / "dataset/full_responsibility"
    status = root / "results/full_responsibility/status.json"
    upstream = root / "results/full_corpus/status.json"
    rows = read_csv(root / "data/api/meetings.csv")
    dates = {r["CONFER_NUM"]: r["DATE"] for r in rows}
    if not dates or len(rows) != len(dates) or any(not re.fullmatch("[0-9]+", k) for k in dates):
        raise ValueError("empty, duplicate or invalid meeting manifest")
    for folder in (work / "chunks", work / "bills", status.parent):
        folder.mkdir(exist_ok=True, parents=True)
    with single_instance(work / ".extractor.lock"), closing(sqlite3.connect(work / "index.sqlite")) as db:
        engine = engine or Extractor(root)
        db.execute("CREATE TABLE IF NOT EXISTS cache (cid TEXT PRIMARY KEY, info TEXT NOT NULL)")
        cache = {cid: json.loads(info) for cid, info in db.execute("SELECT cid,info FROM cache")}
        failed = {}
        while True:
            parent = json.loads(upstream.read_text(encoding="utf-8")) if upstream.exists() else {}
            state, good = collect(root, dates, work, cache, failed, engine, db)
            phase = parent.get("state", "waiting")
            state["upstream_state"] = phase
            if phase == "incomplete":
                state["errors"].append("full_corpus incomplete")
                return save(status, state, "incomplete")
            if phase in ("complete", "complete_with_unavailable"):
                missing = sorted(dates.keys() - good.keys())
                state.update(unavailable_ids=missing, upstream_sha256=parent.get("output_sha256"))
                if (not parent.get("published") or not good or state["failures"]
                        or not (root / "data/speeches.jsonl.gz").is_file()
                        or parent.get("total_meetings") != len(dates)
                        or parent.get("parsed_meetings") != len(good)
                        or missing != parent.get("unavailable_ids", [])
                        or missing != parent.get("missing_ids", [])
                        or bool(missing) != (phase == "complete_with_unavailable")):
                    state["errors"].append("meetings do not reconcile with full_corpus publication")
                else:
                    save(status, state, "merging")
                    try:
                        merge(work, status.with_name("summary.json"), good, state)
                    except (OSError, EOFError, zlib.error, ValueError) as exc:
                        state["errors"].append(str(exc))
                return save(status, state, phase if state["published"] else "incomplete")
            progress = save(status, state, "collecting")
            if not follow:
                return progress
            time.sleep(interval)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--follow", action="store_true")
    mode.add_argument("--once", action="store_true", help="one snapshot (default)")
    p.add_argument("--interval", type=float, default=60)
    args = p.parse_args()
    if args.interval <= 0:
        p.error("use a positive polling interval")
    state = run(follow=args.follow, interval=args.interval)
    return 2 if state["state"] == "incomplete" or state["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
