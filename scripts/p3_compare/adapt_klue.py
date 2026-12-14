"""One epoch of local masked-LM adaptation on an independent Assembly meeting.

Requires torch and transformers only when training. No network or task labels.
The holdout is a fixed set of masked speeches from the same meeting. Its loss
measures token recovery, not generalization to another meeting or political camp.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly.masking import mask  # noqa: E402

CONF, TERM = "40793", "책임"
SEED, MAX_LENGTH, BATCH_SIZE = 170510, 96, 4
TRAIN, HOLDOUT = 256, 64
MLM_RATE, LR = 0.15, 2e-5
MODELS = ROOT / "dataset/models"


def split_speeches(records, manifests):
    """Filter and deduplicate after masking, before the seeded split."""
    for year in (2017, 2022):
        if CONF in {str(k) for k in manifests[year]}:
            raise ValueError(f"Meeting {CONF} overlaps the {year} pilot")
    unique = set()
    for row in records:
        if str(row["conf"]) != CONF:
            continue
        if not row["date"].startswith("2016-"):
            raise ValueError(f"Unexpected date for meeting {CONF}")
        text = " ".join((row.get("text") or "").split())
        if len(text) >= 100 and TERM not in text:
            unique.add(mask(text, row["date"]))
    if len(unique) < 2:
        raise ValueError("Need separate training and holdout speeches")
    pool = sorted(unique)
    random.Random(SEED).shuffle(pool)
    n = min(len(pool), TRAIN + HOLDOUT)
    n_test = max(1, round(n * HOLDOUT / (TRAIN + HOLDOUT)))
    return pool[:n - n_test], pool[n - n_test:n], len(pool)


def masked_inputs(texts, tokenizer, seed):
    """One CPU draw per split, reused without modification for both evaluations."""
    import torch

    enc = tokenizer(texts, truncation=True, max_length=MAX_LENGTH, padding=True,
                    return_tensors="pt", return_token_type_ids=False)
    ids, attention = enc["input_ids"], enc["attention_mask"]
    special = set(tokenizer.all_special_ids)
    eligible = attention.bool().clone()
    for token_id in special:
        eligible &= ids != token_id
    if not eligible.any(dim=1).all():
        raise ValueError("Speech without any eligible tokens")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    selected = (torch.rand(ids.shape, generator=rng) < MLM_RATE) & eligible
    # At least one supervised position keeps even a single-example loss finite.
    for i in torch.where(~selected.any(dim=1))[0]:
        j = torch.multinomial(eligible[i].float(), 1, generator=rng)
        selected[i, j] = True

    labels = ids.masked_fill(~selected, -100)
    draw = torch.rand(ids.shape, generator=rng)
    inputs = ids.clone()
    inputs[selected & (draw < 0.8)] = tokenizer.mask_token_id
    replace = selected & (draw >= 0.8) & (draw < 0.9)
    vocab = torch.tensor([i for i in range(len(tokenizer)) if i not in special])
    inputs[replace] = vocab[torch.randint(len(vocab), (int(replace.sum()),), generator=rng)]
    data = {"input_ids": inputs, "attention_mask": attention, "labels": labels}
    return data, {"speeches": len(texts), "tokens": int(eligible.sum()), "masked_tokens": int(selected.sum())}


def run_epoch(model, data, device, micro_batch_size=1, optimizer=None):
    """Average by predicted tokens. Microbatches bound peak activation memory."""
    import torch

    training = optimizer is not None
    model.train(training)
    n = len(data["labels"])
    total_loss, total_tokens, steps = 0.0, 0, 0
    started = time.perf_counter()
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for start in range(0, n, BATCH_SIZE):
            stop = min(n, start + BATCH_SIZE)
            count = int((data["labels"][start:stop] != -100).sum())
            for i in range(start, stop, micro_batch_size):
                j = min(i + micro_batch_size, stop)
                # The tokenizer uses right padding. Trim trailing padding locally.
                width = int(data["attention_mask"][i:j].sum(dim=1).max())
                # RobertaForMaskedLM flattens labels with view(-1).
                batch = {k: v[i:j, :width].contiguous().to(device) for k, v in data.items()}
                size = int((data["labels"][i:j] != -100).sum())
                loss = model(**batch).loss
                value = loss.item()
                if not math.isfinite(value):
                    raise FloatingPointError("Non-finite MLM loss")
                total_loss += value * size
                if training:
                    (loss * (size / count)).backward()
                del loss
            total_tokens += count
            if training:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
                if steps == 1 or steps % 4 == 0 or stop == n:
                    print(f"Step {steps}/{math.ceil(n / BATCH_SIZE)}  MLM loss {total_loss/total_tokens:.5f}"
                          f"  {time.perf_counter()-started:.1f}s", flush=True)
    return total_loss / total_tokens, steps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--micro-batch-size", type=int, choices=(1, 2, 4), default=1)
    ap.add_argument("--model", type=Path, default=MODELS / "klue-roberta-base")
    ap.add_argument("--out-model", type=Path, default=MODELS / "klue-roberta-assembly-mini")
    ap.add_argument("--out", type=Path, default=ROOT / "results/agenda_pilot/adaptation.json")
    args = ap.parse_args(argv)
    if args.threads < 1 or args.model.resolve() == args.out_model.resolve():
        ap.error("Use positive threads and a separate output model directory")
    if not (args.model / "model.safetensors").is_file():
        ap.error("Local model.safetensors is required")

    started = time.perf_counter()
    manifests = {year: json.loads((ROOT / f"dataset/pilot-{year}/meetings.json").read_text(encoding="utf-8-sig"))
                 for year in (2017, 2022)}
    with gzip.open(ROOT / "data/speeches_sample.jsonl.gz", "rt", encoding="utf-8-sig") as source:
        train, held, available = split_speeches(map(json.loads, source), manifests)
    print(f"Meeting {CONF}  eligible={available} train={len(train)} holdout={len(held)}", flush=True)

    import torch
    import transformers
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    from transformers.optimization import Adafactor

    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    options = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **options)
    tokenizer.padding_side = "right"
    training, train_stats = masked_inputs(train, tokenizer, SEED)
    validation, held_stats = masked_inputs(held, tokenizer, SEED + 1)
    if args.device.startswith("cuda"):
        # Leave headroom for other active workloads on this 8 GiB desktop.
        free, total = torch.cuda.mem_get_info()
        if free < 1800 * 2**20:
            raise RuntimeError("Not enough free memory for this CUDA run; use --device cpu")
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1500 * 2**20 / total))
    model = AutoModelForMaskedLM.from_pretrained(
        args.model, use_safetensors=True, dtype=torch.float32, **options
    ).to(args.device)
    model.requires_grad_(True)
    print(f"Loaded local model on {args.device}  FP32  {args.threads} threads", flush=True)
    before, _ = run_epoch(model, validation, args.device, args.micro_batch_size)
    print(f"Holdout MLM loss before {before:.5f}", flush=True)
    optimizer = Adafactor(model.parameters(), lr=LR, scale_parameter=False,
                          relative_step=False, warmup_init=False)
    train_loss, steps = run_epoch(model, training, args.device, args.micro_batch_size, optimizer)
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    after, _ = run_epoch(model, validation, args.device, args.micro_batch_size)
    print(f"Holdout MLM loss after {after:.5f}  Saving checkpoint", flush=True)
    model.save_pretrained(args.out_model, safe_serialization=True)
    tokenizer.save_pretrained(args.out_model)
    report = {
        "conf": CONF, "year": 2016, "pilot_overlap": {"2017": False, "2022": False},
        "excluded_term": TERM, "min_chars": 100, "masked_party_and_status": True,
        "eligible_speeches": available, "train": train_stats, "holdout": held_stats,
        "seed": SEED, "holdout_mask_seed": SEED + 1, "fixed_holdout_mask": True,
        "max_length": MAX_LENGTH, "mask_probability": MLM_RATE, "minimum_targets_per_speech": 1,
        "mask_random_keep": [0.8, 0.1, 0.1], "batch_size": BATCH_SIZE,
        "micro_batch_size": args.micro_batch_size, "epochs": 1, "optimizer_steps": steps,
        "optimizer": "Adafactor", "learning_rate": LR, "scale_parameter": False,
        "relative_step": False, "warmup_init": False,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": args.device, "threads": torch.get_num_threads(), "dtype": "float32",
        "allocated_peak_mib": (round(torch.cuda.max_memory_allocated() / 2**20, 2)
                               if args.device.startswith("cuda") else None),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "base_model": args.model.name, "adapted_model": args.out_model.name,
        "train_loss": train_loss, "holdout_loss_before": before, "holdout_loss_after": after,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out_model} and {args.out} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
