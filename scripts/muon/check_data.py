"""CPU-only check of the proxy config's data pipeline on the real dataset. No GPU needed.

Builds the train and eval loaders exactly as main.py does, then reports:
  - the dataset format (pretokenized `input_ids` or raw `text` tokenized on the fly) and size
  - the holdout split sizes and tokens per sample (how much truncation at max_seq_len)
  - eval batches: masked fraction, no labels on padding, masks identical across loader rebuilds
  - train loader throughput (tokens/s), to compare with the GPU's training throughput

Run it anywhere that has the data, the environment and access to the tokenizer (a login node is fine,
it takes a minute or two):

    python scripts/muon/check_data.py                       # uses yamls/muon/proxy.yaml
    python scripts/muon/check_data.py variables.data_local=/other/path --workers 4
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # same as the training scripts

import numpy as np
import torch
import transformers
from omegaconf import OmegaConf as om

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src import text_data  # noqa: E402


def load_config(path, overrides):
    with open("yamls/defaults.yaml") as f:
        cfg = om.merge(om.load(f), om.load(path), om.from_cli(overrides))
    if om.is_missing(cfg, "run_name"):
        cfg.run_name = "check-data"
    return cfg


def describe_raw_dataset(local, split):
    split_path = os.path.join(local, split) if split else local
    index = json.load(open(os.path.join(split_path, "index.json")))
    shards = index["shards"]
    first = shards[0]
    total = sum(s["samples"] for s in shards)
    size = sum(s["raw_data"]["bytes"] for s in shards)
    columns = dict(zip(first["column_names"], first["column_encodings"]))
    print(f"Dataset {split_path}")
    print(f"  {len(shards)} shards, {total:,} samples, {size / 1e9:.1f} GB, compression={first.get('compression')}")
    print(f"  columns: {columns}")
    if "input_ids" in columns:
        print("  format: pretokenized (input_ids)")
    elif "text" in columns:
        print("  format: raw text, tokenized on the fly by the dataloader workers")
    else:
        print("  WARNING: no `input_ids` or `text` column; the dataloader will not work")
    return total


def check_eval(cfg, tokenizer):
    print(f"\nEval loader (holdout part '{cfg.eval_loader.dataset.holdout_part}')")
    t0 = time.time()
    loader = text_data.build_text_dataloader(cfg.eval_loader, tokenizer, cfg.device_eval_batch_size, None)
    lengths, n_masked, n_tokens, labels_on_pad, first = [], 0, 0, 0, None
    for batch in loader:
        first = first or batch
        mask = batch["attention_mask"].bool()
        lengths.extend(mask.sum(1).tolist())
        n_masked += ((batch["labels"] != -100) & mask).sum().item()
        n_tokens += mask.sum().item()
        labels_on_pad += ((batch["labels"] != -100) & ~mask).sum().item()
    lengths = np.array(lengths)
    max_len = cfg.variables.max_seq_len
    print(f"  {len(lengths):,} samples, {n_tokens:,} tokens, read in {time.time() - t0:.0f}s")
    print(
        f"  tokens/sample: mean {lengths.mean():.0f}, median {np.median(lengths):.0f}, "
        f"p10 {np.percentile(lengths, 10):.0f}, p90 {np.percentile(lengths, 90):.0f}; "
        f"{(lengths >= max_len).mean():.0%} reach max_seq_len={max_len} (truncated or exactly full)"
    )
    print(f"  masked fraction {n_masked / n_tokens:.3f} (expect ~{cfg.variables.mlm_probability}), labels on padding: {labels_on_pad}")
    again = next(iter(text_data.build_text_dataloader(cfg.eval_loader, tokenizer, cfg.device_eval_batch_size, None)))
    same = all(torch.equal(first[k], again[k]) for k in first)
    print(f"  masks identical when the loader is rebuilt: {same}")
    ok = labels_on_pad == 0 and same and abs(n_masked / n_tokens - cfg.variables.mlm_probability) < 0.02
    return lengths, ok


def check_train(cfg, tokenizer, gpus, num_batches):
    device_batch = cfg.global_train_batch_size // gpus
    print(f"\nTrain loader (holdout part '{cfg.train_loader.dataset.holdout_part}'), "
          f"{device_batch} samples per GPU batch, {cfg.train_loader.num_workers} workers")
    loader = text_data.build_text_dataloader(
        cfg.train_loader, tokenizer, device_batch, device_microbatch_size=cfg.device_train_microbatch_size
    )
    it = iter(loader)
    t0 = time.time()
    batch = next(it)
    print(f"  first batch after {time.time() - t0:.0f}s (worker startup): "
          + ", ".join(f"{k} {tuple(v.shape)}" for k, v in batch.items() if torch.is_tensor(v)))
    tokens = masked = 0
    t0 = time.time()
    for _ in range(num_batches):
        batch = next(it)
        mask = batch["attention_mask"].bool()
        tokens += mask.sum().item()
        masked += ((batch["labels"] != -100) & mask).sum().item()
    dt = time.time() - t0
    slots = batch["input_ids"].numel()
    print(f"  {num_batches} batches in {dt:.1f}s: {tokens / dt:,.0f} tokens/s "
          f"({tokens / num_batches:,.0f} real tokens per batch, {tokens / num_batches / slots:.1%} of {slots:,} slots filled)")
    print(f"  masked fraction {masked / tokens:.3f}")
    return tokens / dt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="yamls/muon/proxy.yaml")
    parser.add_argument("--gpus", type=int, default=1, help="GPUs per run (sets the per-GPU batch size)")
    parser.add_argument("--workers", type=int, default=None, help="override train_loader.num_workers")
    parser.add_argument("--batches", type=int, default=30, help="train batches to time (the packer prefetches 5)")
    parser.add_argument("--skip-train", action="store_true")
    args, overrides = parser.parse_known_args()

    cfg = load_config(args.config, overrides)
    if args.workers is not None:
        cfg.train_loader.num_workers = args.workers
    if cfg.train_loader.num_workers == 0:
        cfg.train_loader.prefetch_factor = None
        cfg.train_loader.persistent_workers = False

    total = describe_raw_dataset(cfg.train_loader.dataset.local, cfg.train_loader.dataset.get("split"))
    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg.model.tokenizer_name)
    print(f"Tokenizer {cfg.model.tokenizer_name}: vocab {len(tokenizer):,}, pad {tokenizer.pad_token_id}, "
          f"mask {tokenizer.mask_token_id} (config uses pad {cfg.train_loader.pad_token_id}, "
          f"mask {cfg.train_loader.mask_token_id})")

    lengths, eval_ok = check_eval(cfg, tokenizer)
    est = lengths.mean() * total
    print(f"\nEstimated tokens per epoch after truncation: {est / 1e9:.2f}B")
    duration = str(cfg.max_duration).replace("_", "")
    if duration.endswith("tok"):
        run_tokens = float(duration.removesuffix("tok"))
        print(f"One {run_tokens / 1e9:.1f}B-token run uses {run_tokens / est:.0%} of an epoch")

    if not args.skip_train:
        check_train(cfg, tokenizer, args.gpus, args.batches)
        print("  Training needs the loader to stay ahead of the GPU: compare with throughput/tokens_per_sec\n"
              "  from the smoke test. If it is not comfortably faster, raise train_loader.num_workers.")

    print("\nEval checks passed." if eval_ok else "\nWARNING: an eval check failed (see above).")
    sys.stdout.flush()
    os._exit(0 if eval_ok else 1)  # skip waiting on dataloader worker / prefetch thread shutdown


if __name__ == "__main__":
    main()
