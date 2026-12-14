"""Local KLUE comparison for verified real and transplanted noun occurrences.

python scripts/p3_compare/injection_lm.py [--full] --device cuda

Each model sees the same tokenized inputs. Rows in each float32 .npy file
are addressed by context id, even though inference is sorted by length.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gc
import hashlib
from itertools import islice
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.p3_compare.encode_agenda import target_indices  # noqa: E402
from scripts.p3_compare.fetch_klue import FOLDER, HASHES, REVISION, valid  # noqa: E402
from scripts.p3_compare.injection_corpus import folders, records, save  # noqa: E402

LIMIT = 512
TOKEN_BUDGET = 3072
DIM = 768
MODELS = {"base": FOLDER, "tuned": FOLDER.parent / "klue-roberta-assembly-mini"}


@dataclass(slots=True)
class Example:
    id: int
    ids: np.ndarray
    positions: tuple[int, ...]


def _example(row, ids, offsets, limit=LIMIT):
    """Keep original token IDs and both special tokens when cropping."""
    cid, text, a, b = row["id"], row["text"], row["start"], row["end"]
    if not 0 <= a < b <= len(text) or text[a:b] != row["word"]:
        raise ValueError(f"{cid}: surface form mismatch")
    if len(ids) != len(offsets) or offsets[0] != (0, 0) or offsets[-1] != (0, 0):
        raise ValueError(f"{cid}: malformed tokenizer output")
    positions = target_indices(offsets, (a, b))
    if len(ids) > limit:
        capacity = limit - 2
        width = positions[-1] - positions[0] + 1
        if width > capacity:
            raise ValueError(f"{cid}: target exceeds context limit")
        first = max(1, min(positions[0] - (capacity-width)//2, len(ids)-1-capacity))
        ids = [ids[0], *ids[first:first+capacity], ids[-1]]
        positions = [p-first+1 for p in positions]
    return Example(cid, np.asarray(ids, dtype=np.int32), tuple(positions))


def prepare(rows, tokenizer):
    """Avoid materializing all raw sentences, mapping lists or tokenizer objects."""
    data, widths = [], Counter()
    cropped = unknown = 0
    rows = iter(rows)
    while block := list(islice(rows, 256)):
        batch = tokenizer([r["text"] for r in block], add_special_tokens=True,
                          padding=False, truncation=False, return_offsets_mapping=True,
                          return_attention_mask=False, return_token_type_ids=False,
                          verbose=False)
        for row, ids, mapping in zip(block, batch["input_ids"], batch["offset_mapping"], strict=True):
            if row["id"] != len(data):
                raise ValueError("Context IDs must be contiguous and start at zero")
            example = _example(row, ids, mapping)
            cropped += len(ids) > LIMIT
            unknown += any(example.ids[i] == tokenizer.unk_token_id for i in example.positions)
            widths[len(example.positions)] += 1
            data.append(example)
    if not data:
        raise ValueError("No contexts to encode")
    data.sort(key=lambda e: len(e.ids), reverse=True)
    return data, dict(n=len(data), offset_verified=len(data), cropped=cropped,
                      target_contains_unk=unknown, target_subwords=dict(sorted(widths.items())))


def _batches(data, batch_size):
    start = 0
    while start < len(data):
        size = min(batch_size, TOKEN_BUDGET // len(data[start].ids))
        yield data[start:start+size]
        start += size


def _pool(model, batch, pad, device):
    """Pool subword pieces on the device. Transfer only normalized vectors."""
    import torch
    n, width = len(batch), max(len(e.ids) for e in batch)
    slots = max(len(e.positions) for e in batch)
    ids = np.full((n, width), pad, dtype=np.int64)
    attention = np.zeros_like(ids)
    cols = np.zeros((n, slots), dtype=np.int64)
    weights = np.zeros((n, slots), dtype=np.float32)
    for j, e in enumerate(batch):
        ids[j, :len(e.ids)] = e.ids
        attention[j, :len(e.ids)] = 1
        k = len(e.positions)
        cols[j, :k] = e.positions
        weights[j, :k] = 1 / (4*k)
    hidden = model(input_ids=torch.from_numpy(ids).to(device),
                   attention_mask=torch.from_numpy(attention).to(device),
                   output_hidden_states=True).hidden_states
    ii = torch.arange(n, device=device)[:, None]
    jj = torch.from_numpy(cols).to(device)
    selected = torch.stack([h[ii, jj] for h in hidden[-4:]]).float().sum(0)
    means = (selected * torch.from_numpy(weights).to(device).unsqueeze(-1)).sum(1)
    vectors = torch.nn.functional.normalize(means, dim=-1).cpu().numpy()
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Invalid occurrence vector")
    return vectors


def write_matrix(path, data, model, pad, device, batch_size=24, dim=DIM):
    """Caller provides a staging path, never a published result."""
    import torch
    output = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(data), dim))
    done, threshold = 0, 4096
    try:
        with torch.inference_mode():
            for batch in _batches(data, batch_size):
                output[[e.id for e in batch]] = _pool(model, batch, pad, device)
                done += len(batch)
                if done >= threshold or done == len(data):
                    print(path.name, done, "/", len(data), flush=True)
                    threshold += 4096
        output.flush()
    finally:
        # Windows will not replace a memory-mapped file while it is open.
        del output


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--batch-size", type=int, default=24)
    args = ap.parse_args(argv)
    if args.batch_size < 1:
        ap.error("Batch size must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    started = time.perf_counter()
    work, out = folders(args.full)
    source = work / "contexts.jsonl.gz"
    digest = _digest(source)
    if not all(valid(FOLDER / name, h) for name, h in HASHES.items()):
        raise ValueError("Check pinned local tokenizer and weights")
    for folder in MODELS.values():
        if not (folder / "model.safetensors").is_file():
            raise FileNotFoundError(folder / "model.safetensors")

    import torch
    import transformers
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    torch.set_num_threads(4)
    cuda = args.device == "cuda"
    if cuda:
        _, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(1., 1200 * 2**20 / total))
    dtype = torch.float16 if cuda else torch.float32
    opts = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(FOLDER, use_fast=True, **opts)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for offset mapping")
    t = time.perf_counter()
    data, report = prepare(records(source), tokenizer)
    pad = tokenizer.pad_token_id
    del tokenizer
    report.update(source_sha256=digest, base_revision=REVISION, device=args.device,
                  batch_size=args.batch_size, max_batch_tokens=TOKEN_BUDGET, max_length=LIMIT,
                  dimension=DIM, layers=[-4, -3, -2, -1], model_dtype=str(dtype),
                  pooling_dtype="float32", output_dtype="float32", torch=torch.__version__,
                  transformers=transformers.__version__, models={},
                  tokenize_seconds=round(time.perf_counter()-t, 2))
    print("Prepared", report["n"], "contexts, cropped", report["cropped"], flush=True)
    with TemporaryDirectory(dir=work, prefix="lm-") as folder:
        stage = Path(folder)
        for name, checkpoint in MODELS.items():
            t = time.perf_counter()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            model = AutoModelForMaskedLM.from_pretrained(
                checkpoint, use_safetensors=True, dtype=dtype, **opts).base_model
            model.to(args.device).eval()
            loaded = time.perf_counter()
            file = stage / f"{name}.npy"
            write_matrix(file, data, model, pad, args.device, args.batch_size)
            report["models"][name] = dict(
                checkpoint=checkpoint.name, load_seconds=round(loaded-t, 2),
                inference_seconds=round(time.perf_counter()-loaded, 2),
                allocated_peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 2) if cuda else None,
                matrix_sha256=_digest(file))
            del model
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
        if digest != _digest(source):
            raise ValueError("Source changed during inference")
        for name in MODELS:
            (stage / f"{name}.npy").replace(work / f"{name}.npy")
    report["elapsed_seconds"] = round(time.perf_counter()-started, 2)
    save(out / "lm.json", report)
    print("Saved", out / "lm.json", report["elapsed_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
