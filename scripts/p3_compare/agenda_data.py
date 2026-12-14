"""Build a responsibility pilot with verified bills and separate named-issue groups."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from assembly.agenda_sections import bill_sections
from assembly.context_data import _masked_text
from assembly.stance_features import StanceTokenizer
from assembly.tokenizer import MASK_RE
from scripts.p3_compare.make_blind_pairs import (HIDDEN, RATINGS, PARTY_CUES, TIME_CUES,
                                                member_pattern, records, speech_id)

WORK = ROOT / "dataset/agenda_pilot"
OUT = ROOT / "results/agenda_pilot"
TERM = "책임"
SEED = 170510


def issue(conf, surface):
    """Screen locally around a single target. A named issue is NOT a bill ID."""
    s = re.sub(r"\s|…|【|】", "", surface)
    if conf == "40795" and "사망진단서" in s:
        return "사망진단서 작성"
    if "치매국가책임제" in s:
        return "치매 국가책임제"
    if re.search("이태원(?:참사|사고)", s):
        return "이태원 참사"
    if (conf == "44874" and re.search("카카오|SK", s)
            and re.search("화재|먹통|장애|보상|배상", s)):
        return "카카오 서비스 장애"
    if re.search("대장동|화천대유", s):
        return "대장동 개발"
    return None


def offsets(text, tokenizer):
    """Re-align repeated targets to their original Korean noun spans."""
    start = 0
    for chunk in MASK_RE.split(text):
        if chunk and not MASK_RE.fullmatch(chunk):
            prior = ""
            for t in tokenizer.kiwi.tokenize(chunk):
                tag = t.tag.split("-")[0]
                if t.form == TERM and tag in {"NNG", "NNP", "XR"} and prior != "XPN":
                    if chunk[t.start:t.end] != TERM:
                        raise ValueError("Nonliteral target")
                    yield start + t.start
                prior = tag
        start += len(chunk)


def fragment(text, pos, names):
    if text[pos:pos+2] != TERM:
        raise ValueError("Bad target position")

    def hide(part):
        part = MASK_RE.sub(HIDDEN, PARTY_CUES.sub(HIDDEN, part))
        part = TIME_CUES.sub(HIDDEN, names.sub(HIDDEN, part))
        return re.sub(r"(?:윤|尹|한)\s*(?:대통령|정부)|친윤|비윤|현\s*정부", HIDDEN, part)

    a, b = hide(text[:pos])[-80:], hide(text[pos+2:])[:80]
    a = re.sub(r"^(?:가림〕|림〕|〕)", HIDDEN, a)
    b = re.sub(r"〔(?:가림|가)?$", HIDDEN, b)
    return "…" + a + "【책임】" + b + "…"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def gather():
    old = ROOT / "dataset/pilot-2017/responsibility"
    previous = {(k["conf_"+s], int(k["seq_"+s])) for k in read_csv(old / "private_key.csv")
                for s in "AB"}
    extra = [r["name"] for r in read_csv(ROOT / "data/api/members.csv") if r["dae"] == "21"]
    names = member_pattern(extra + ["윤석열", "한덕수", "한동훈", "이재명", "김건희"])
    groups = defaultdict(list)
    audit = Counter()
    tokenizer = StanceTokenizer(num_workers=1)
    for year in (2017, 2022):
        folder = ROOT / "dataset" / f"pilot-{year}"
        manifest = json.loads((folder / "meetings.json").read_text(encoding="utf-8"))
        sections = {}
        for conf in manifest:
            with gzip.open(ROOT / "data/raw" / f"{conf}.html.gz", "rt",
                           encoding="utf-8", errors="replace") as f:
                sections[conf] = bill_sections(f.read(), conf)
        audit["meetings"] += len(manifest)
        audit["single_bills"] += sum(len(set(s.values())) for s in sections.values())
        by_turn = defaultdict(list)
        for r in records(folder / "contexts_screened.jsonl.gz"):
            if r["term"] == TERM:
                by_turn[speech_id(r)].append(r)
        for speech in records(folder / "speeches.jsonl.gz"):
            k = speech_id(speech)
            if k not in by_turn:
                continue
            if k in previous:
                audit["excluded_previous_speeches"] += 1
                continue
            conf, seq = k
            section = sections[conf].get(seq)
            contexts = sorted(by_turn[k], key=lambda x: x["index"])
            r = contexts[0]
            text = _masked_text(speech["text"], r["date"])
            if section:
                positions = list(offsets(text, tokenizer))
                if len(positions) != len(contexts):
                    raise ValueError(f"Target offset mismatch {k}: {len(positions)} vs {len(contexts)}")
                typ, title = "bill", section.title
                identifier = section.bill_number or section.bill_id
            elif len(contexts) == 1 and text.count(TERM) == 1:
                pos = text.index(TERM)
                title = issue(conf, text[max(0, pos-80):pos+82])
                if not title:
                    continue
                typ = "fixed" if title == "치매 국가책임제" else "issue"
                identifier = title
                positions = [pos]
            else:
                continue
            for pos, row in zip(positions, contexts, strict=True):
                fragment_text = fragment(text, pos, names)
                groups[f"{conf}/{identifier}"].append({
                    "uid": f"{conf}:{seq}:{row['index']}", "conf": conf,
                    "date": row["date"], "seq": seq, "index": row["index"],
                    "title": title, "type": typ, "speaker": row["speaker"], "camp": row["camp"],
                    "year": year, "period": "pre" if row["date"] < f"{year}-05-10" else "post",
                    "text": fragment_text,
                })
        print(year, "candidates", sum(map(len, groups.values())), flush=True)
    return groups, audit


def choose_pairs(groups):
    """One deterministic representative context per speaker per group.
    Build both types where possible, allowing reuse for a descriptive comparison.
    """
    rng = random.Random(SEED)
    choices = []
    for group, items in sorted(groups.items()):
        speakers = {}
        for row in sorted(items, key=lambda r: hashlib.sha256(
                f"{SEED}|{r['uid']}".encode()).digest()):
            speakers.setdefault(row["speaker"], row)
        subsets = defaultdict(list)
        for a, b in itertools.combinations(speakers.values(), 2):
            rel = "within" if a["camp"] == b["camp"] else "between"
            subsets[rel].append((a, b))
        if "between" not in subsets:
            continue
        use = Counter()
        for pairs in subsets.values():
            rng.shuffle(pairs)
        for i in range(2):
            for rel in ("within", "between"):
                if not subsets[rel]:
                    continue
                a, b = min(subsets[rel], key=lambda pair: sum(use[x["uid"]] for x in pair))
                subsets[rel].remove((a, b))
                use.update([a["uid"], b["uid"]])
                if rng.random() < .5:
                    a, b = b, a
                choices.append((group, rel, a, b))
    rng.shuffle(choices)
    return choices


def write_data(groups, audit):
    WORK.mkdir(exist_ok=True, parents=True)
    public, private = [], []
    for i, (group, relation, a, b) in enumerate(choose_pairs(groups), 1):
        pid = f"P{20000+i:05d}"
        public.append([pid, a["text"], b["text"], *([""]*len(RATINGS))])
        private.append([pid, group, a["period"], relation, a["uid"], b["uid"]])
    for name, cols, rows in [
        ("blind_pairs", ["pair_id", "text_A", "text_B", *RATINGS], public),
        ("pair_key", ["pair_id", "group", "period", "relation", "uid_A", "uid_B"], private)]:
        target = WORK / f"{name}.csv"
        if target.exists() and name == "blind_pairs":
            old = read_csv(target)
            if any(r[k] for r in old for k in RATINGS):
                raise ValueError("Do not overwrite existing ratings")
        with target.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            writer.writerows(rows)
    (WORK / "groups.json").write_text(json.dumps(
        {"groups": groups, "audit": audit}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(audit, len(public), "review pairs")
    for group, items in sorted(groups.items()):
        print(group, items[0]["type"], len(items),
              dict(Counter(dict((r["speaker"], r["camp"]) for r in items).values())))


if __name__ == "__main__":
    write_data(*gather())
