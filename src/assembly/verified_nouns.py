"""Locate ordinary nouns in masked Korean text and verify individual edits.

Offsets use Python character indices in the masked string, never byte offsets.
An eligible substitution preserves the ending class, literal noun span and
an independent common-noun reading. This is a morphology check only.
"""
from __future__ import annotations

import re
import unicodedata

from .tokenizer import CONTENT, MASK_RE

_WORD = re.compile("[가-힣]{2,6}")
_AFTER_CODA = {"은", "이", "을", "과", "이나", "이랑", "이라도", "이란"}
_AFTER_VOWEL = {"는", "가", "를", "와", "나", "랑", "라도", "란"}
# Check unambiguous bare particles even if an ill-formed ending was tagged
# as a copula or ending. A copula in e.g. "복지입니다" is not a subject particle.
_BARE = re.compile(r"(으로|로|이나|이랑|[은는이가을를과와나랑])(?=$|[^가-힣])")


def coda(word: str) -> int:
    """Classify the jongseong of a Hangul syllable: none=0, rieul=1, other=2."""
    if not word or not "가" <= word[-1] <= "힣":
        raise ValueError("Expected a final precomposed Hangul syllable")
    n = (ord(word[-1]) - ord("가")) % 28
    return 0 if n == 0 else 1 if n == 8 else 2


def _particle_ok(word, surface):
    if surface in _AFTER_CODA:
        return coda(word) != 0
    if surface in _AFTER_VOWEL:
        return coda(word) == 0
    if surface in {"으로", "으로서", "으로써"}:
        return coda(word) == 2
    if surface in {"로", "로서", "로써"}:
        return coda(word) != 2
    return True


def _independent(text, start, end, word, following, offset):
    if start and not text[start - 1].isspace():
        return False
    if end == len(text) or text[end].isspace():
        return True
    if unicodedata.category(text[end]).startswith("P"):
        return True
    if following is None or offset + following.start != end:
        return False
    tag = following.tag.split("-")[0]
    if tag != "VCP" and not tag.startswith(("J", "E")):
        return False
    bare = _BARE.match(text, end)
    if bare and not _particle_ok(word, bare[0]):
        return False
    if tag.startswith("J"):
        return _particle_ok(word, text[end:offset + following.end])
    return True


def analyze(text: str, tokenizer) -> tuple[list[str], list[dict]]:
    """Return Tokenizer's content stream and its exact 2–6 syllable NNG hits.

    Include bound occurrences in the denominator but only permit transplants
    from independent ones. Mask boundaries and XPN handling mirror Tokenizer.
    Each unmasked substring is sent to Kiwi exactly once.
    """
    tokens, hits = [], []
    offset = 0
    for part in MASK_RE.split(text):
        if not part:
            continue
        if MASK_RE.fullmatch(part):
            tokens.append(part)
            offset += len(part)
            continue
        raw = tokenizer.kiwi.tokenize(part)
        index = len(tokens)
        tokens.extend(tokenizer._morphs(raw))
        for i, morph in enumerate(raw):
            tag = morph.tag.split("-")[0]
            if tag not in CONTENT:
                continue
            if (tag == "NNG" and _WORD.fullmatch(morph.form)
                    and tokens[index] == morph.form
                    and part[morph.start:morph.end] == morph.form):
                start, end = offset + morph.start, offset + morph.end
                following = raw[i+1] if i+1 < len(raw) else None
                ok = _independent(text, start, end, morph.form, following, offset)
                hits.append(dict(word=morph.form, start=start, end=end, index=index, independent=ok))
            index += 1
        offset += len(part)
    return tokens, hits


def transplant(text: str, hit: dict, target: str, tokenizer):
    """Replace one validated independent donor, or return None on rejection."""
    start, end, donor = hit["start"], hit["end"], hit["word"]
    if (not hit["independent"] or not _WORD.fullmatch(target) or target in text
            or not 0 <= start < end <= len(text) or text[start:end] != donor
            or coda(donor) != coda(target)):
        return None
    changed = text[:start] + target + text[end:]
    tokens, hits = analyze(changed, tokenizer)
    if tokens.count(target) != 1:
        return None
    for new in hits:
        if (new["word"] == target and new["start"] == start
                and new["end"] == start + len(target) and new["independent"]):
            return changed, tokens, new
    return None
