"""Local-only RoBERTa embeddings at the marked Korean noun span."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare.agenda_data import WORK, TERM, OUT
from scripts.p3_compare.fetch_klue import FOLDER, REVISION, valid, HASHES


def clear_context(marked):
    if marked.count("【책임】") != 1:
        raise ValueError("Expected exactly one marker")
    left, right = marked.strip("…").split("【책임】")
    def clean(s):
        return re.sub(r"〈?〔가림〕〉?", " ", s)
    a, b = clean(left), clean(right)
    return a+TERM+b, (len(a), len(a)+len(TERM))


def target_indices(offsets, span):
    start, end = span
    indexes = [i for i, (a, b) in enumerate(offsets) if a < end and b > start and b > a]
    covered = {x for i in indexes for x in range(*offsets[i])}
    if not indexes or not set(range(start, end)) <= covered:
        raise ValueError("Target span was lost in tokenization")
    return indexes


def corpus():
    raw = (WORK / "groups.json").read_bytes()
    items = sorted((r for g in json.loads(raw)["groups"].values() for r in g), key=lambda r:r["uid"])
    if len({row["uid"] for row in items}) != len(items):
        raise ValueError("Ambiguous target identifier")
    return items, hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def encode(items, folder, device="cpu"):
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    torch.set_num_threads(4)
    opts = dict(trust_remote_code=False, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(FOLDER, use_fast=True, **opts)
    if not tok.is_fast:
        raise ValueError("Need offsets from a fast tokenizer")
    model = AutoModelForMaskedLM.from_pretrained(folder, use_safetensors=True,
                                               dtype=torch.float32, **opts).base_model
    model.to(device).eval()
    vectors, lengths = [], []
    with torch.inference_mode():
        for i in range(0, len(items), 6):
            texts, spans = zip(*(clear_context(r["text"]) for r in items[i:i+6]))
            batch = tok(list(texts), return_tensors="pt", padding=True,
                        return_offsets_mapping=True, return_token_type_ids=False)
            offsets = batch.pop("offset_mapping").tolist()
            hs = model(**batch.to(device), output_hidden_states=True).hidden_states
            for j, span in enumerate(spans):
                index = target_indices(offsets[j], span)
                lengths.append(len(index))
                # First average subword pieces and the final four hidden layers.
                vector = torch.stack([h[j, index, :] for h in hs[-4:]]).mean((0,1))
                vectors.append(vector.cpu().numpy())
    matrix = np.asarray(vectors, dtype=np.float64)
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm < 1e-10).any():
        raise ValueError("Invalid embedding")
    return matrix / norm, lengths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--models", nargs="+", choices=["base", "tuned"], default=["base", "tuned"])
    args = p.parse_args()
    if not all(valid(FOLDER / name, digest) for name, digest in HASHES.items()):
        raise ValueError("Check pinned model files")
    items, digest = corpus()
    for mode in args.models:
        start = time.perf_counter()
        folder = FOLDER if mode == "base" else FOLDER.parent / "klue-roberta-assembly-mini"
        matrix, widths = encode(items, folder, args.device)
        np.savez_compressed(WORK / f"{mode}.npz", vectors=matrix, sample=digest,
                            ids=[r["uid"] for r in items])
        info = {"model": folder.name, "base_revision": REVISION, "inputs": len(items),
                "dimension": matrix.shape[1], "layers": [-4, -3, -2, -1],
                "target_subwords": {str(k):widths.count(k) for k in sorted(set(widths))},
                "device":args.device, "sample":digest, "seconds":round(time.perf_counter()-start,2)}
        OUT.mkdir(exist_ok=True, parents=True)
        (OUT / f"{mode}.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
        print(mode, info, flush=True)


if __name__ == "__main__":
    main()
