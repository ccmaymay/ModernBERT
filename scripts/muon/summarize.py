#!/usr/bin/env python
"""Summarize proxy runs from their SLURM logs (no wandb needed).

    python scripts/muon/summarize.py                     # all logs in logs/muon/
    python scripts/muon/summarize.py --filter muon --curves
    python scripts/muon/summarize.py --csv results.csv

For each run (identified by the `run_name:` line in the printed config, so resumed runs spread over
several log files are merged) prints: progress, final held-out eval loss (MLM cross entropy), best
eval loss, final eval masked-token accuracy, recent train loss and median throughput.
Sorted by final eval loss (lower is better).
"""

import argparse
import csv
import glob
import math
import os
import re
import statistics
from collections import defaultdict

RUN_NAME = re.compile(r"^run_name: (\S+)\s*$")
TRAIN_PROGRESS = re.compile(r"^\[(token|batch|sample)=(\d+)/(\d+)\]:")
METRIC = re.compile(r"^\s+(Train|Eval) (\S+): (\S+)\s*$")


def job_id(path: str) -> int:
    m = re.search(r"-(\d+)\.out$", path)
    return int(m.group(1)) if m else 0


def parse_logs(paths):
    runs = defaultdict(lambda: {"evals": [], "train_loss": [], "throughput": [], "progress": None, "files": set()})
    for path in sorted(paths, key=job_id):
        run, position = None, None
        with open(path, errors="replace") as f:
            for line in f:
                if m := RUN_NAME.match(line):
                    run = m.group(1)
                    runs[run]["files"].add(os.path.basename(path))
                    continue
                if run is None:
                    continue
                r = runs[run]
                if m := TRAIN_PROGRESS.match(line):
                    position = (m.group(1), int(m.group(2)), int(m.group(3)))
                    r["progress"] = position
                    continue
                if (m := METRIC.match(line)) is None:
                    continue
                kind, name, value = m.groups()
                try:
                    value = float(value)
                except ValueError:
                    continue
                if kind == "Eval" and name.endswith("LanguageCrossEntropy"):
                    r["evals"].append({"position": position, "ce": value})
                elif kind == "Eval" and name.endswith("MaskedAccuracy") and r["evals"]:
                    r["evals"][-1]["acc"] = value
                elif kind == "Train" and name == "loss/train/total":
                    r["train_loss"].append(value)
                elif kind == "Train" and name == "throughput/tokens_per_sec":
                    r["throughput"].append(value)
    return runs


def summarize(runs):
    rows = []
    for name, r in runs.items():
        evals = r["evals"]
        unit, cur, total = r["progress"] or ("?", 0, 0)
        recent = r["train_loss"][-10:]
        rows.append(
            {
                "run": name,
                "progress": f"{cur / total:.0%}" if total else "?",
                "n_evals": len(evals),
                "final_eval_ce": evals[-1]["ce"] if evals else math.nan,
                "best_eval_ce": min(e["ce"] for e in evals) if evals else math.nan,
                "final_eval_acc": evals[-1].get("acc", math.nan) if evals else math.nan,
                "train_loss_recent": statistics.mean(recent) if recent else math.nan,
                "tokens_per_sec": statistics.median(r["throughput"]) if r["throughput"] else math.nan,
                "diverged": any(not math.isfinite(x) for x in r["train_loss"]),
                "evals": evals,
                "files": ",".join(sorted(r["files"])),
            }
        )
    rows.sort(key=lambda row: (math.isnan(row["final_eval_ce"]), row["final_eval_ce"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="*", default=None, help="log files (default: logs/muon/*.out)")
    parser.add_argument("--filter", default=None, help="only runs whose name contains this string")
    parser.add_argument("--curves", action="store_true", help="also print each run's eval-loss curve")
    parser.add_argument("--csv", default=None, help="write the summary table to this CSV file")
    args = parser.parse_args()

    paths = args.logs or glob.glob("logs/muon/*.out")
    rows = summarize(parse_logs(paths))
    if args.filter:
        rows = [row for row in rows if args.filter in row["run"]]
    if not rows:
        print("No runs found.")
        return

    best = rows[0]["final_eval_ce"]
    width = max(len(row["run"]) for row in rows)
    print(f"{'run':<{width}}  progress  evals  final_eval_ce  (vs best)  best_ce  eval_acc  train_loss  tok/s")
    for row in rows:
        delta = row["final_eval_ce"] - best
        flag = "  DIVERGED" if row["diverged"] else ""
        print(
            f"{row['run']:<{width}}  {row['progress']:>8}  {row['n_evals']:>5}  {row['final_eval_ce']:>13.4f}"
            f"  {delta:>+9.4f}  {row['best_eval_ce']:>7.4f}  {row['final_eval_acc']:>8.4f}"
            f"  {row['train_loss_recent']:>10.4f}  {row['tokens_per_sec']:>6.0f}{flag}"
        )
    if args.curves:
        print("\nEval loss curves (training position of the most recent train log line -> eval CE):")
        for row in rows:
            points = ", ".join(
                f"{e['position'][1] / e['position'][2]:.0%}:{e['ce']:.3f}" if e["position"] else f"?:{e['ce']:.3f}"
                for e in row["evals"]
            )
            print(f"  {row['run']}: {points}")
    if args.csv:
        fields = [k for k in rows[0] if k != "evals"]
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row[k] for k in fields})
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
