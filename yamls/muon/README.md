# Muon vs. StableAdamW proxy sweep

Goal: find out whether Muon, once its hyperparameters are tuned, beats the tuned baseline optimizer
(`decoupled_stableadamw`) for FlexBERT MLM pretraining, using short single-GPU "proxy" runs.

## What's here

| File | What it does |
|---|---|
| `src/muon.py` | Muon optimizer. Muon updates the hidden 2D weight matrices (attention `Wqkv`/`Wo`, MLP `Wi`/`Wo`, `head.dense`). Everything else (embeddings / tied decoder, norms, biases) uses StableAdamW, through the same code as the baseline. Selected with `optimizer.name: muon`. |
| `yamls/muon/proxy.yaml` | Proxy config: same model as `local-test.yaml`, 1B tokens, ~590K-token batches (~1,700 steps), warmup/stable/decay LR schedule, held-out eval every 10%. |
| `scripts/muon/check_data.py` | CPU-only check of the data pipeline on the real dataset (format, holdout sizes, eval masks, loader speed). |
| `scripts/muon/smoke.sbatch` | ~30 min check that everything works, plus a throughput measurement. |
| `scripts/muon/submit.sh` | Submits one run to SLURM. |
| `scripts/muon/sweep.sh` | Submits each phase of the sweep (below). |
| `scripts/muon/summarize.py` | Builds a results table from the SLURM logs. |
| `tests/test_muon.py` | CPU unit tests (`python -m pytest tests/test_muon.py`). |

**Held-out eval set.** There was no validation split, so the train and eval loaders both set
`holdout_samples: 8192`. This removes 8192 samples, in blocks spread evenly across the dataset, from
training and evaluates on exactly those. Eval masks are fixed per sample, so every run is scored on the
same masked tokens. The metric to compare is `metrics/eval/LanguageCrossEntropy`, the held-out MLM loss
(lower is better).

## One-time setup (on the grid)

```bash
cd /path/to/modernbert && git checkout mct-muon && git pull
source .venv/bin/activate      # the environment from skipjack-install.sh
mkdir -p logs/muon
wandb login                    # or: export WANDB_MODE=offline (summarize.py works without wandb)
```

Checkpoints go to `checkpoints/muon/<run_name>` in the repo by default, at roughly 3–4 GB per run with
only the latest kept. To use a bigger filesystem, `export SAVE_ROOT=/weka/...` before submitting.
If your cluster needs an account, `export ACCOUNT=...`.

## Steps

**0. Data check** (CPU only, a minute or two; a CPU node is fine, e.g. via
`/apps/helpers/interact -n 2 -m 16G -p med -a bvandur1`):
```bash
python scripts/muon/check_data.py
```
It prints whether the dataset is pretokenized or raw text (tokenized on the fly), the holdout sizes,
tokens per sample, eval-mask checks, and how many tokens/s the train loader can supply. It exits
non-zero if an eval check fails.

**1. Smoke test** (1 GPU, about 30 min):
```bash
sbatch --partition=h200 scripts/muon/smoke.sbatch
```
Extra arguments are passed to every run as config overrides. Outside SLURM, run it with
`bash scripts/muon/smoke.sbatch [overrides]`.
Check the log in `logs/muon/muon-smoke-<jobid>.out` for:
- `NoStreamingDataset ...: N samples total, using holdout part 'train'/'val'`: the dataset size.
- `MuonStableAdamW parameter groups`: which parameters went to Muon and which to Adam.
- Train loss falling, and `Eval metrics/eval/LanguageCrossEntropy` printed every 20 batches.
- The third run resuming from the batch-40 checkpoint (not starting over) and finishing at batch 60.
- `throughput/tokens_per_sec`. One proxy run takes about `1e9 / tokens_per_sec` seconds. Set `TIME`
  for the real runs from this, with some margin.

**2. Baseline LR sweep** (5 runs):
```bash
TIME=06:00:00 scripts/muon/sweep.sh baseline
```
Tests StableAdamW at lr ∈ {2e-4, 4e-4, 8e-4, 1.6e-3}, plus a second seed at 8e-4. The seed-to-seed
difference is the noise floor. If the best LR is at either end of the grid, extend the grid.

**3. Muon LR sweep** (5 runs), passing the best baseline LR:
```bash
scripts/muon/sweep.sh muon-lr 4e-4
```
Tests `muon_lr` at {0.5, 1, 2, 4, 8} × the baseline LR. The non-Muon parameters keep the baseline LR.

**4. Muon ablations** (6 runs), at the best Muon LR: Muon weight decay {0, 10×}, Q/K/V and GLU splitting,
momentum 0.9, and 0.5× / 2× LR for the Adam-managed parameters.
```bash
scripts/muon/sweep.sh muon-ablate 4e-4 1.6e-3
```

**5. Confirm** (4 runs): two more seeds for the best baseline and the best Muon setting. Pass any
ablation that helped as extra overrides.
```bash
scripts/muon/sweep.sh confirm 4e-4 1.6e-3 optimizer.muon_split_qkv=true optimizer.muon_split_glu=true
```

Prefix any `sweep.sh` command with `DRY_RUN=1` to see what would be submitted. Resubmitting an existing
run name resumes that run. To restart a run from scratch, delete its checkpoint folder first.

## Reading results

```bash
python scripts/muon/summarize.py            # table sorted by final eval loss
python scripts/muon/summarize.py --curves   # eval loss at each 10% of training
python scripts/muon/summarize.py --csv results.csv
```

What counts as a meaningful improvement: the final eval-loss gap between the best Muon and best
baseline should be several times the seed-to-seed spread, and in the same direction for every seed.
Also check the eval curves. "Muon reaches the baseline's final loss with X% fewer tokens" is the
usual way to report a speedup.

## Notes and caveats

- **Muon LR scale.** The default `muon_update_scale: match_adamw` scales updates to an RMS similar to
  AdamW's (Moonshot's recipe), so Muon LRs sit in the same range as AdamW LRs. `spectral` is Keller
  Jordan's original scaling, which needs LRs around 0.02.
- **Weight decay** is "fully decoupled" for both optimizers, as in the baseline: each step multiplies
  weights by `1 - wd * lr / peak_lr`. So `muon_weight_decay` and `weight_decay` are on the same scale,
  and changing an LR doesn't change the effective weight decay.
- **Muon only covers ~110M of ~310M parameters.** The 256k × 768 embedding is most of the model and
  stays on Adam.
- **Proxy vs. production.** The proxy batch (~590K tokens) is 8× smaller than production (~4.7M) and the
  runs are short. Optimizer rankings can change with batch size and run length, so check a promising
  result with a longer and/or larger-batch run before drawing conclusions.
- **Keep comparisons like-for-like:** same GPU count and same config apart from the optimizer settings.
- **GPU types.** The environment from `skipjack-install.sh` pins torch 2.3 (CUDA 12.1) and an x86_64
  flash-attn wheel built for Ampere/Hopper. Use the h200 partition. Blackwell GPUs (b200, DGX Spark)
  need a newer torch, flash-attn and Composer, which is a separate upgrade.
- **DDP only.** Muon (like the existing grad-norm logging) assumes every GPU holds full gradients. It
  won't work with FSDP as written.
