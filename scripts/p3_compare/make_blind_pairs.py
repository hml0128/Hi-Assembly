"""Make a blind, human-rated development sample. Give raters only blind_pairs.csv.

Cells are 2017 pre/post × within/between camps, never across time. The token index
is not a character offset. Reject ambiguous speeches rather than highlighting an
arbitrary repetition. Name/date masking reduces cues but issues and wording may
still reveal party or period. Review excerpts before distributing them.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.assembly.masking import PARTY, RULING, mask  # noqa: E402

START, FLIP, END = "2016-05-10", "2017-05-10", "2018-05-10"
CAMPS = ("conservative", "democratic")
RATINGS = ("meaning_0_4", "same_topic", "stance_A", "stance_B", "criterion_A", "criterion_B")
KEY_FIELDS = ("date", "speaker", "camp", "conf", "seq", "index")
HIDDEN = "〔가림〕"
PARTY_CUES = re.compile(r"국민의\s+당|바른\s+정당|(?<![가-힣])(?:여\s*(?:·|ㆍ|와)?\s*야|[여야]\s+당)")
TIME_CUES = re.compile(
    r"(?<!\d)(?:19|20)\d{2}(?:\s*년|[./-]\d{1,2}[./-]\d{1,2})?"
    r"|(?:제\s*)?\d+대\s*(?:국회|대통령)|제\s*\d+회\s*국회"
    r"|(?:문|박|文|朴)\s*(?:대통령|정부)|친박|친문|비박|비문"
)


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def speech_id(row):
    return str(row["conf"]), int(row["seq"])


def member_pattern(extra_names):
    names = {"박근혜", "황교안", "문재인", "이명박", "노무현", "김대중", "박정희"}
    with (ROOT / "data/api/members.csv").open(encoding="utf-8-sig") as f:
        for m in csv.DictReader(f):
            if m["dae"] == "20":
                names.update((m["name"], m["name_hanja"]))
    names.update(re.sub(r"\(.*?\)$", "", name).strip() for name in extra_names)
    # Include spellings with spaces between name components and the party
    # initials occasionally used to distinguish members with identical names.
    parts = [r"\s*".join(map(re.escape, n)) for n in sorted(names, key=lambda n: (-len(n), n))
             if len(n) >= 2]
    return re.compile("(?:" + "|".join(parts) + r")(?:\([가-힣]{1,2}\))?")


def excerpt(text, day, names, term):
    text = mask(PARTY_CUES.sub(HIDDEN, " ".join(text.split())), day)
    text = text.replace(PARTY, HIDDEN).replace(RULING, HIDDEN)
    text = TIME_CUES.sub(HIDDEN, names.sub(HIDDEN, text))
    if text.count(term) != 1:
        return None
    left, right = text.split(term)
    # Always prefix the untrusted speech fragment, including for spreadsheet readers.
    return f"…{left[-80:]}【{term}】{right[:80]}…"


def candidates(contexts, speeches, term):
    # Filter before joining. Out-of-window rows do not affect counts, names or RNG.
    rows = {}
    repeated = set()
    for row in records(contexts):
        if row["term"] != term or not START <= row["date"] < END or row["camp"] not in CAMPS:
            continue
        date.fromisoformat(row["date"])
        key = speech_id(row)
        if key in rows:
            repeated.add(key)
        rows[key] = {field: row[field] for field in (*KEY_FIELDS, "stratum", "kind")}
    excluded = Counter(repeated_context=len(repeated))
    for key in repeated:
        del rows[key]
    raw, duplicates, names = {}, set(), set()
    if rows:
        for r in records(speeches):
            if not START <= r["date"] < END:
                continue
            key = speech_id(r)
            if key not in rows:
                continue
            if key in raw:
                duplicates.add(key)
            raw[key] = r
            if r.get("name"):
                names.add(r["name"])
    pattern = member_pattern(names)
    eligible = []
    for key, row in rows.items():
        if not all(row[k] for k in ("speaker", "stratum", "kind", "conf")):
            excluded["missing_metadata"] += 1
        elif key in duplicates:
            excluded["duplicate_source"] += 1
        elif key not in raw:
            excluded["missing_source"] += 1
        elif raw[key]["date"] != row["date"]:
            excluded["date_mismatch"] += 1
        else:
            fragment = excerpt(raw[key]["text"], row["date"], pattern, term)
            if fragment is None:
                excluded["absent_or_repeated_surface"] += 1
            else:
                row["text"] = fragment
                eligible.append(row)
    return eligible, dict(excluded)


def find_pair(pool, camps, same_meeting):
    # A single pass over a shuffled pool, without a quadratic list of pairs.
    first = {}
    for key, row in pool.items():
        if row["camp"] not in camps:
            continue
        bucket = (row["stratum"], row["kind"], row["conf"] if same_meeting else None)
        other = camps[1] if row["camp"] == camps[0] else camps[0]
        match = first.get((bucket, other))
        if match is not None and pool[match]["speaker"] != row["speaker"]:
            return match, key
        first.setdefault((bucket, row["camp"]), key)
    return None


def sample(rows, limit, rng):
    """Greedy matching by tier. Alternate cells and prefer the less used within-camp group."""
    rng.shuffle(rows)
    pairs, cells = [], {}
    for period in ("pre", "post"):
        pool = {speech_id(r): r for r in rows if (r["date"] < FLIP) == (period == "pre")}
        counts = Counter()
        for relation in ("within", "between"):
            cells[f"{period}_{relation}"] = dict(requested=limit, generated=0, shortfall=limit,
                                                 same_meeting=0, same_stratum_kind=0)
        for tier in ("same_meeting", "same_stratum_kind"):
            todo = ["within", "between"]
            rng.shuffle(todo)
            while todo:
                relation = todo.pop(0)
                cell = cells[f"{period}_{relation}"]
                if not cell["shortfall"]:
                    continue
                options = [CAMPS]
                if relation == "within":
                    options = [(c, c) for c in CAMPS]
                    rng.shuffle(options)
                    options.sort(key=lambda x: counts[x[0]])
                for camps in options:
                    found = find_pair(pool, camps, tier == "same_meeting")
                    if found:
                        sides = [pool.pop(key) for key in found]
                        rng.shuffle(sides)
                        pairs.append((period, relation, tier, sides))
                        if relation == "within":
                            counts[camps[0]] += 1
                        cell[tier] += 1
                        cell["generated"] += 1
                        cell["shortfall"] -= 1
                        todo.append(relation)
                        break
        cells[f"{period}_within"]["by_camp"] = {camp: counts[camp] for camp in CAMPS}
    rng.shuffle(pairs)
    return pairs, cells


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contexts", type=Path, required=True)
    ap.add_argument("--speeches", type=Path, required=True)
    ap.add_argument("--term", default="공정")
    ap.add_argument("--pairs-per-cell", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20170510)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if not args.term.strip() or args.pairs_per_cell < 1:
        ap.error("Provide a nonempty term and a positive number of pairs per cell.")
    out = args.out_dir
    if (out / "blind_pairs.csv").exists():
        with (out / "blind_pairs.csv").open(encoding="utf-8-sig", newline="") as sheet:
            if any(row.get(k) for row in csv.DictReader(sheet) for k in RATINGS):
                ap.error("Existing ratings found. Choose a different --out-dir.")
    rows, excluded = candidates(args.contexts, args.speeches, args.term)
    pairs, cells = sample(rows, args.pairs_per_cell, random.Random(args.seed))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "blind_pairs.csv").open("w", encoding="utf-8-sig", newline="") as sheet, \
            (out / "private_key.csv").open("w", encoding="utf-8-sig", newline="") as private:
        blind, key = csv.writer(sheet), csv.writer(private)
        blind.writerow(["pair_id", "text_A", "text_B", *RATINGS])
        key.writerow(["pair_id", "period", "relation", "match", "stratum", "kind",
                      *(f"{k}_{side}" for side in "AB" for k in KEY_FIELDS)])
        for i, (period, relation, tier, sides) in enumerate(pairs, 1):
            pid = f"P{i:05d}"
            a, b = sides
            blind.writerow([pid, a["text"], b["text"], *([""] * len(RATINGS))])
            key.writerow([pid, period, relation, tier, a["stratum"], a["kind"],
                          *(r[k] for r in sides for k in KEY_FIELDS)])
    summary = dict(term=args.term, seed=args.seed, start_inclusive=START, flip=FLIP,
                   end_exclusive=END, eligible_speeches=len(rows), excluded_speeches=excluded,
                   requested_pairs=4 * args.pairs_per_cell, generated_pairs=len(pairs),
                   shortfall=4 * args.pairs_per_cell - len(pairs), cells=cells,
                   notes=[
                       "평가자에게는 blind_pairs.csv만 전달합니다. 출처는 국회사무처 국회회의록시스템입니다.",
                       "meaning_0_4는 1 전혀 다름 ~ 4 매우 유사, 0은 판단 불가입니다.",
                       "발언에 대상어가 한 번만 확인되는 경우를 사용합니다. 앞뒤 각 80자까지 제시합니다.",
                       "의원명, 정당, 여야, 연도 등은 규칙으로 가렸습니다. 동명이의어 과잉 가림이나 사건·호칭 등 잔여 단서를 검토하세요.",
                       "동일 회의 우선의 무복원 탐욕 매칭으로 표본 부족이 발생할 수 있습니다. 같은 위원회 계보와 회의 유형도 동일 의제를 보장하지 않습니다.",
                   ])
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(f"{len(pairs)} / {4 * args.pairs_per_cell} pairs -> {out}")


if __name__ == "__main__":
    main()
