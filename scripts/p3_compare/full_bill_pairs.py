"""Count and export independent cross-camp pairs within each meeting and official bill.

Use the first 책임 occurrence of the earliest eligible speech per member in a
meeting/bill. A member may contribute to other bills or meetings. 'new' is
rematched after excluding speeches in either earlier review, so it can overlap
'all'. Give raters only one blind_pairs.csv. Rule-based masking cannot hide all
contextual clues. A common bill section alone cannot establish semantic agreement.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from assembly.masking import mask
from scripts.p3_compare.agenda_data import TERM, fragment, member_pattern, read_csv
from scripts.p3_compare.full_corpus import publish, sha, staging
from scripts.p3_compare.full_responsibility import YEARS, study_period
from scripts.p3_compare.make_blind_pairs import CAMPS, HIDDEN, RATINGS, records

CELLS = [(y, p) for y in YEARS for p in ("pre", "post")]
MARK = f"【{TERM}】"
CONTACT = re.compile(r"[\w.+-]+@[\w.-]+|(?<!\d)(?:0\d{1,2}[-. ]?\d{3,4}[-. ]?\d{4}|\d{6}[- ]?\d{7})(?!\d)")


def masked_excerpt(text, day, names):
    """Fail closed on missing, oversized or unmarked excerpts. Never load raw minutes."""
    if not isinstance(text, str) or not text.startswith("…") or not text.endswith("…"):
        return None
    if text.count(MARK) != 1:
        return None
    left, right = text[1:-1].split(MARK)
    if max(len(left), len(right)) > 80:
        return None

    def hide(part):
        return CONTACT.sub(HIDDEN, mask(re.sub(r"\s+", " ", part), day))

    left, right = hide(left), hide(right)
    return fragment(left + TERM + right, len(left), names)


def select(row, names):
    """Validate a single official bill and the first mention. Retain only needed fields."""
    cid, bill, speaker = row.get("conf"), row.get("bill_id"), row.get("speaker")
    if not all(isinstance(v, str) and v.strip().casefold() not in
               {"", "none", "na", "nan", "null", "unknown", "n/a", "-", "?"}
               for v in (cid, bill, speaker)):
        return None
    if (not re.fullmatch("[0-9]+", cid) or not re.fullmatch("[A-Za-z0-9_]+", bill)
            or not re.fullmatch(rf"{cid}:item[0-9]+:{bill}", row.get("bill_key") or "")
            or row.get("camp") not in CAMPS):
        return None
    number = row.get("bill_number")
    if number is not None and not re.fullmatch("[0-9]+", str(number)):
        return None
    group = f"{cid}/{number or bill}"
    if group != row.get("group"):
        return None
    seq, index, offset = row.get("seq"), row.get("index"), row.get("char_offset")
    if not all(type(i) is int and i >= 0 for i in (seq, index, offset)):
        return None
    if (row.get("uid") != f"{cid}:{seq}:{index}" or not row.get("indices")
            or row["indices"][0] != index):
        return None
    day = row.get("date")
    try:
        day = date.fromisoformat(day).isoformat()
    except (TypeError, ValueError):
        return None
    cell = study_period(day)
    if cell not in CELLS or cell != (row.get("year"), row.get("period")):
        return None
    text = masked_excerpt(row.get("text"), day, names)
    if text is None:
        return None
    flags = [row.get("previous_review"), row.get("previous_agenda")]
    return dict(conf=cid, bill=bill, group=group, day=day, cell=cell, seq=seq, uid=row["uid"],
                speaker=speaker.strip(), camp=row["camp"], text=text,
                reviewed=any(f is True for f in flags), new=all(f is False for f in flags))


def gather(source, names):
    audit = Counter()
    speeches, dates, camps = set(), {}, defaultdict(set)
    rows = []
    for row in records(source):
        audit["source_speeches"] += 1
        if row.get("term") != TERM or row.get("type") != "bill":
            continue
        audit["bill_speeches"] += 1
        item = select(row, names)
        if not item:
            audit["invalid_or_missing"] += 1
            continue
        cid, day = item["conf"], item["day"]
        key = cid, item["seq"]
        if key in speeches or dates.setdefault(cid, day) != day:
            raise ValueError("duplicate bill speech or inconsistent meeting date")
        speeches.add(key)
        camps[cid, item["speaker"]].add(item["camp"])
        rows.append(item)
    # Never let an ambiguous member appear on either side of this meeting.
    valid = [r for r in rows if len(camps[r["conf"], r["speaker"]]) == 1]
    audit["conflicting_camp_speeches"] = len(rows) - len(valid)
    audit["previously_reviewed"] = sum(r["reviewed"] for r in valid)
    audit["unknown_review_status"] = sum(not r["reviewed"] and not r["new"] for r in valid)
    return valid, audit


def order(uid):
    return hashlib.sha256(f"full-bill-v1|{uid}".encode()).digest()


def match(rows):
    """Compute maximum disjoint speaker pairs per meeting/bill, not all Cartesian pairs."""
    groups = defaultdict(dict)
    for r in sorted(rows, key=lambda v: v["seq"]):
        groups[r["conf"], r["bill"]].setdefault(r["speaker"], r)
    pairs = []
    both = cross = 0
    for people in groups.values():
        sides = [sorted((r for r in people.values() if r["camp"] == camp),
                        key=lambda r: order(r["uid"])) for camp in CAMPS]
        if not all(sides):
            continue
        both += 1
        cross += len(sides[0]) * len(sides[1])
        for a, b in zip(*sides):
            if a["group"] != b["group"]:
                raise ValueError("inconsistent official number for one bill")
            if order(a["uid"] + "|" + b["uid"])[0] % 2:
                a, b = b, a
            pairs.append((a, b))
    counts = dict(speeches=len(rows), speakers=len({r["speaker"] for r in rows}),
                  meeting_bills=len(groups), both_camps=both,
                  speaker_slots=sum(len(g) for g in groups.values()),
                  possible_speaker_combinations=cross, pairs=len(pairs),
                  paired_meetings=len({a["conf"] for a, b in pairs}),
                  paired_speakers=len({r["speaker"] for pair in pairs for r in pair}))
    return counts, sorted(pairs, key=lambda pair: order("|".join(r["uid"] for r in pair)))


def csv_bytes(header, rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode("utf-8-sig")


def sheets(folder, pairs, start):
    blind, private = [], []
    for i, (a, b) in enumerate(pairs, 1):
        pid = f"P{start+i:05d}"
        blind.append([pid, a["text"], b["text"], *([""] * len(RATINGS))])
        private.append([pid, a["group"], a["cell"][1], "between", a["uid"], b["uid"]])
    return {
        folder / "blind_pairs.csv": csv_bytes(["pair_id", "text_A", "text_B", *RATINGS], blind),
        folder / "pair_key.csv": csv_bytes(
            ["pair_id", "group", "period", "relation", "uid_A", "uid_B"], private),
    }


def build(root, parent):
    work = root / "dataset/full_responsibility"
    source = work / "contexts.jsonl.gz"
    if (parent.get("published") is not True
            or parent.get("state") not in {"complete", "complete_with_unavailable"}
            or parent.get("contexts_sha256") != sha(source)):
        raise ValueError("full_responsibility publication missing or changed")
    extra = [r[k] for r in read_csv(root / "data/api/members.csv") if r["dae"] == "21"
             for k in ("name", "name_hanja") if r.get(k)]
    names = member_pattern(extra + ["윤석열", "한덕수", "한동훈", "이재명", "김건희"])
    rows, audit = gather(source, names)
    if audit["source_speeches"] != parent.get("speeches"):
        raise ValueError("published context count mismatch")
    stats = {"audit": audit, "unavailable_meetings": len(parent.get("unavailable_ids", []))}
    files = {}
    for name, pool, start in [("all", rows, 30000), ("new", [r for r in rows if r["new"]], 30000+len(rows))]:
        total, pairs = match(pool)
        cells = [dict(year=y, period=p, **match([r for r in pool if r["cell"] == (y, p)])[0])
                 for y, p in CELLS]
        stats[name] = dict(total=total, by_cell=cells)
        files.update(sheets(work / "bill_pairs" / name, pairs, start))
    report = root / "results/full_responsibility/bill_pairs.json"
    files[report] = (json.dumps(stats, indent=2) + "\n").encode()
    # Check every destination before creating any output, including the ratings.
    for path, data in files.items():
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"existing {path.name} differs, preserved")
    for path, data in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with staging(path) as tmp:
                tmp.write_bytes(data)
                publish(tmp, path)
    return stats


def run(root=ROOT, follow=False, interval=60):
    status = root / "results/full_responsibility/status.json"
    while True:
        state = json.loads(status.read_text(encoding="utf-8")) if status.exists() else {}
        if state.get("state") in ("complete", "complete_with_unavailable"):
            return build(root, state)
        if state.get("state") == "incomplete" or not follow:
            raise ValueError("full_responsibility not complete")
        time.sleep(interval)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--follow", action="store_true")
    mode.add_argument("--once", action="store_true", help="require final contexts now (default)")
    p.add_argument("--interval", type=float, default=60)
    args = p.parse_args()
    if args.interval <= 0:
        p.error("use a positive polling interval")
    try:
        stats = run(follow=args.follow, interval=args.interval)
    except (ValueError, OSError, EOFError) as exc:
        p.error(str(exc))
    for name in ("all", "new"):
        total = stats[name]["total"]
        print(f"{name}: {total['pairs']} pairs across {total['both_camps']} meeting/bill groups")


if __name__ == "__main__":
    main()
