"""Stream member speeches and their masked concept contexts from parsed minutes.

The camp mapping is provisional and mirrors scripts/p2_prep/gate_counts.py.
Use iter_exposures for speech denominators, including speeches with no targets.
"""
from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict
from functools import lru_cache
from itertools import groupby

from .committees import committee_info
from .masking import PARTY, RULING, mask
from .parties import PartyResolver, SpeakerJoin, is_member_speech
from .stance_features import StanceTokenizer


_CAMPS = {
    **dict.fromkeys(("새누리당(2012)", "자유한국당", "미래통합당", "국민의힘", "미래한국당"), "conservative"),
    **dict.fromkeys(("더불어민주당", "더불어시민당", "열린민주당"), "democratic"),
}

# Suppress a particular occurrence rather than dropping a whole speech that
# also discusses fairness. Keep the preceding industry word and distinguish
# "공정한 거래" (fair dealing) from "공정거래위원회" (the regulator).
_NON_FAIRNESS = re.compile(
    r"(?P<industry>(?:제조|생산|화학|공사)\s*)공정(?![하한해했성])"
    r"|(?<!불)공정(?:위(?:원[회장])?|률|표|\s*관리|\s*거래(?:\s*위원[회장])?)"
)

# High-precision exclusions identified by inspecting 2017 examples, applied
# identically to both years. A token index cannot disambiguate repeated surface
# forms reliably, so remove the speech for 공정 only. Leave other terms intact.
_PROCESS_OR_PROJECT = re.compile(
    r"(?:동북|반도체|작업|시공|건설|용접|정제|가공|제작|건축|처리|수확)\s*공정(?![하한해했성])"
    r"|공정(?:별|율|안전|에서\s*노출|\s*자동화)"
    r"|공정이\s*(?:(?:다\s*)?끝났|서로\s*연관|\d+[^.?!]{0,14}지연)"
    r"|공정(?:이|은|도|을)?\s*(?:한\s*|약\s*)?\d+(?:\.\d+)?\s*(?:%|퍼센트)"
)


def screen_fairness(path, contexts):
    """Return retained contexts and audit counts before collapsing repetitions."""
    def source(row):
        return str(row["conf"]), row["seq"]

    targets = {source(r) for r in contexts if r["term"] == "공정"}
    removed = set()
    if targets:
        for speech in _members(path):
            sid = source(speech)
            if sid in targets and _PROCESS_OR_PROJECT.search(speech.get("text") or ""):
                removed.add(sid)
    kept = [r for r in contexts if r["term"] != "공정" or source(r) not in removed]
    return kept, {"removed_speeches": len(removed), "removed_mentions": len(contexts)-len(kept)}


def _masked_text(text, date):
    # Reuse a tokenizer-safe placeholder. All placeholders are removed from features.
    return _NON_FAIRNESS.sub(r"\g<industry>" + PARTY, mask(text, date))


def _members(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            speech = json.loads(line)
            if is_member_speech(speech):
                yield speech


def _speeches(path, resolver, include_other, targets=None):
    join = SpeakerJoin(resolver)
    # Even a speech without a target can identify an ambiguous speaker elsewhere.
    join.learn(_members(path))

    @lru_cache(maxsize=8192)
    def party_on(speaker, dae, date):
        return resolver.party_on(speaker, dae, date, main=True)

    for speech in _members(path):
        text = speech.get("text") or ""
        if targets is not None and not any(term in text for term in targets):
            continue
        speaker, _ = join.member(speech)
        if speaker is None:
            continue
        date = speech["date"]
        party = party_on(speaker, speech["dae"], date)
        if party is None:
            continue
        camp = _CAMPS.get(party, "other")
        if camp == "other" and not include_other:
            continue
        yield {
            "date": date,
            "speaker": speaker,
            "camp": camp,
            "stratum": committee_info(speech["comm"], date)["stratum"],
            "kind": speech["kind"],
            "conf": str(speech["conf"]),
            "seq": speech["seq"],
        }, text


def iter_exposures(path, *, include_other=False):
    """Yield one metadata record per eligible speech without loading Kiwi."""
    for meta, _ in _speeches(path, PartyResolver(), include_other):
        yield meta


def iter_contexts(path, terms, *, window=12, include_other=False):
    """Yield each exact token match with up to `window` tokens on either side.

    The raw substring prefilter is intended for literal noun targets. It can miss
    forms that only become matches after normalization, spacing changes or
    lemmatization. Index (zero-based) and total_tokens refer to the full masked
    speech before filtering names, mask markers and target repetitions.
    """
    if not isinstance(window, int) or window < 0:
        raise ValueError("window must be a nonnegative integer")
    targets = {terms} if isinstance(terms, str) else set(terms)
    if not targets:
        return
    if not all(isinstance(term, str) and term.strip() for term in targets):
        raise ValueError("terms must contain nonempty strings")
    resolver = PartyResolver()
    excluded = {name for name, _ in resolver.by_name} | {PARTY, RULING}
    tokenize = StanceTokenizer(num_workers=1)
    for meta, text in _speeches(path, resolver, include_other, targets):
        words = tokenize(_masked_text(text, meta["date"]))
        for index, term in enumerate(words):
            if term not in targets:
                continue
            nearby = words[max(0, index - window):index] + words[index + 1:index + 1 + window]
            yield {
                **meta,
                "term": term,
                "tokens": [word for word in nearby if word != term and word not in excluded],
                "index": index,
                "total_tokens": len(words),
            }


def _control_pool(speeches, speakers, resolver, tokenize, targets, excluded, window):
    """Tokenize only eligible same-meeting, same-member speeches, once each."""
    join = SpeakerJoin(resolver)
    join.learn(speeches)
    pool = defaultdict(list)
    for speech in speeches:
        text = speech.get("text") or ""
        if not text or any(term in text for term in targets):
            continue
        speaker, _ = join.member(speech)
        if speaker not in speakers:
            continue
        words = tokenize(_masked_text(text, speech["date"]))
        if not targets.isdisjoint(words):
            continue
        visible = [i for i, word in enumerate(words) if word not in excluded]
        if len(visible) < 5:
            continue
        center = visible[len(visible) // 2]
        left = [w for w in words[max(0, center - window):center] if w not in excluded]
        right = [w for w in words[center + 1:center + 1 + window] if w not in excluded]
        pool[speaker].append((speech["seq"], len(words), left, right))
    return pool


def iter_controls(path, contexts, terms, *, window=12, resolver=None, tokenize=None):
    """Match first occurrences to target-free turns by the same member in the same meeting.

    The parser writes contiguous meetings. Buffer only one meeting per pass and
    resolve ambiguous member IDs using photos in that meeting. Match the longest
    contexts first, prefer similar speech lengths, and never reuse a control
    turn for a given term. Drop unmatched contexts rather than padding them.
    All metadata except control_seq refers to the original target occurrence.
    """
    if not isinstance(window, int) or window < 0:
        raise ValueError("window must be a nonnegative integer")
    targets = {terms} if isinstance(terms, str) else set(terms)
    by_meeting = defaultdict(dict)
    for row in contexts:
        targets.add(row["term"])
        by_meeting[str(row["conf"])].setdefault((row["seq"], row["term"]), row)
    if not by_meeting or not window:
        return

    if resolver is None:
        resolver = PartyResolver()
    excluded = {name for name, _ in resolver.by_name} | {PARTY, RULING}
    if tokenize is None:
        tokenize = StanceTokenizer(num_workers=1)
    for conf, records in groupby(_members(path), key=lambda r: str(r["conf"])):
        if conf not in by_meeting:
            continue
        rows = by_meeting[conf].values()
        speakers = {row["speaker"] for row in rows}
        pool = _control_pool(list(records), speakers, resolver, tokenize, targets, excluded, window)
        used = defaultdict(set)
        for row in sorted(rows, key=lambda r: (-len(r["tokens"]), r["seq"], r["term"])):
            n = len(row["tokens"])
            if not n:
                continue
            taken = used[row["term"]]
            eligible = (
                turn for turn in pool[row["speaker"]]
                if turn[0] != row["seq"] and turn[0] not in taken and len(turn[2]) + len(turn[3]) >= n
            )
            best = min(eligible, default=None, key=lambda turn: (
                abs(turn[1] - row["total_tokens"]), abs(turn[0] - row["seq"]), turn[0],
            ))
            if best is None:
                continue
            seq, _, left, right = best
            taken.add(seq)
            # Take the nearest n visible neighbors around the omitted median.
            k = max(n - len(right), min(n // 2, len(left)))
            tokens = left[len(left) - k:] + right[:n - k]
            yield {**row, "tokens": tokens, "control_seq": seq}
