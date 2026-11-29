#!/usr/bin/env python
"""Phase 3 – run Baseline / Standard Cascade / Smart Cascade on HumanEval.

Examples
--------
# Paper setup (Colab T4 / any CUDA GPU, 4-bit NF4):
python scripts/run_benchmark.py --backend hf --out results/humaneval_hf

# Laptop with Ollama (ollama pull qwen2.5-coder:1.5b && ollama pull mistral:7b-instruct):
python scripts/run_benchmark.py --backend ollama --out results/humaneval_ollama

# Pipeline check without any model (built-in demo tasks, simulated replies):
python scripts/run_benchmark.py --backend mock --dataset demo --out results/mock_check

# Extension: adaptive summary budget (see docs/phase2_proposal.md §5):
python scripts/run_benchmark.py --backend hf --policies smart --adaptive-summary --out results/adaptive

The run is resumable: rows already present in <out>/results.csv are skipped.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from smart_cascade import CascadeConfig, Task  # noqa: E402
from smart_cascade.config import (CHEAP_MODEL_HF, CHEAP_MODEL_OLLAMA,  # noqa: E402
                                  EXPENSIVE_MODEL_HF, EXPENSIVE_MODEL_OLLAMA)
from smart_cascade.policies import POLICIES  # noqa: E402


def load_tasks(spec: str, limit: int | None) -> list[Task]:
    if spec == "demo":
        from smart_cascade.demo_tasks import DEMO_TASKS, demo_task
        tasks = [demo_task(k) for k in DEMO_TASKS]
    elif os.path.exists(spec):
        opener = gzip.open if spec.endswith(".gz") else open
        with opener(spec, "rt", encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        tasks = [Task(r["task_id"], r["prompt"], r["test"], r["entry_point"]) for r in rows]
    else:  # Hugging Face hub id
        from datasets import load_dataset
        ds = load_dataset(spec, split="test")
        tasks = [Task(r["task_id"], r["prompt"], r["test"], r["entry_point"]) for r in ds]
    return tasks[:limit] if limit else tasks


def build_backends(kind: str, cfg: CascadeConfig, args):
    w = cfg.weights
    if kind == "hf":
        from smart_cascade.backends import HFBackend
        return (HFBackend(args.cheap or CHEAP_MODEL_HF, w.cheap, temperature=cfg.temperature),
                HFBackend(args.expensive or EXPENSIVE_MODEL_HF, w.expensive, temperature=cfg.temperature))
    if kind == "ollama":
        from smart_cascade.backends import OllamaBackend
        return (OllamaBackend(args.cheap or CHEAP_MODEL_OLLAMA, w.cheap, args.ollama_host, cfg.temperature),
                OllamaBackend(args.expensive or EXPENSIVE_MODEL_OLLAMA, w.expensive, args.ollama_host, cfg.temperature))
    if kind == "mock":
        from smart_cascade.demo_tasks import make_mock_backends
        return make_mock_backends()
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["hf", "ollama", "mock"], default="hf")
    ap.add_argument("--dataset", default="openai/openai_humaneval",
                    help="HF hub id, path to HumanEval .jsonl(.gz), or 'demo'")
    ap.add_argument("--policies", default="baseline,standard,smart")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cheap", default=None, help="override cheap model id")
    ap.add_argument("--expensive", default=None, help="override expensive model id")
    ap.add_argument("--ollama-host", default="http://localhost:11434")
    ap.add_argument("--adaptive-summary", action="store_true")
    ap.add_argument("--summary-budget", type=int, default=32)
    ap.add_argument("--out", default="results/run")
    args = ap.parse_args()

    cfg = CascadeConfig(adaptive_summary=args.adaptive_summary)
    cfg.budgets.summary = args.summary_budget
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "results.csv")
    trace_path = os.path.join(args.out, "traces.jsonl")
    done = set()
    if os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        done = set(zip(prev.task_id, prev.policy))

    tasks = load_tasks(args.dataset, args.limit)
    cheap, exp = build_backends(args.backend, cfg, args)
    policies = []
    for p in args.policies.split(","):
        cls = POLICIES[p.strip()]
        policies.append(cls(exp, cfg) if p.strip() == "baseline" else cls(cheap, exp, cfg))

    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump({"backend": args.backend, "dataset": args.dataset, "cheap": cheap.name,
                   "expensive": exp.name, "budgets": vars(cfg.budgets),
                   "weights": vars(cfg.weights), "adaptive_summary": cfg.adaptive_summary,
                   "n_tasks": len(tasks), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)

    total = len(tasks) * len(policies)
    k = 0
    for task in tasks:
        for pol in policies:
            k += 1
            if (task.task_id, pol.name) in done:
                continue
            tr = pol.run(task)
            row = tr.to_row(cfg)
            pd.DataFrame([row]).to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)
            with open(trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(tr.to_dict()) + "\n")
            print(f"[{k}/{total}] {task.task_id:<18} {pol.name:<17} "
                  f"pass={int(tr.passed)} esc={int(tr.escalated)} "
                  f"B-tok={row['btokens_total']:.0f} lat={tr.latency_s:.1f}s", flush=True)
    print(f"\nDone. Results -> {csv_path}\nNext: python scripts/analyze_results.py --run {args.out}")


if __name__ == "__main__":
    main()
