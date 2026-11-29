# Phase 3 – Implementation, Training and Benchmarking

**Goal.** Run a baseline alongside the improved model and log quantitative metrics.

## Experiments

**1. Smart Cascade on HumanEval** (164 tasks, Qwen2.5-Coder-1.5B → Mistral-7B, 4-bit NF4, Tesla T4; also published in Ashok, George & Singh, IEEE 2026).

| Policy | Pass@1 | B-Tokens / task | B-Tokens / solved task |
|---|---|---|---|
| 7B only (baseline) | 21.34% | – | 2,722 |
| Standard Cascade | 59.15% | 1,028.0 | 1,738 |
| **Smart Cascade** | **59.76%** | **868.3** (−15.54%, paired t $p = 3.88\times10^{-8}$) | **1,453** |

**2. Bottleneck-Token Transformer, trained from scratch** (1.83 M parameters, byte-level Python, 256-byte context → 128-byte target, 1,024 held-out windows).

| Setting | Bits/byte | KV-cache | Decode latency |
|---|---|---|---|
| Full-context baseline | 1.911 | 2.36 MB | 4.78 ms/token |
| Baseline, last 32 bytes only | 1.935 | 0.98 MB | – |
| Bottleneck-Token Transformer | 1.949 | 0.98 MB (−58.3%) | 2.33 ms/token (−51.2%) |

At equal memory, truncation scored slightly better than the bottleneck on this task; see the report §3.3.

## Deliverables

| Item | Location |
|---|---|
| Report | [`docs/phase3_benchmark_report.md`](../../docs/phase3_benchmark_report.md) |
| Colab notebook (T4 reproduction) | [`notebooks/colab_benchmark.ipynb`](../../notebooks/colab_benchmark.ipynb) |
| Benchmark runner | [`scripts/run_benchmark.py`](../../scripts/run_benchmark.py) |
| Analysis, statistics, figures | [`scripts/analyze_results.py`](../../scripts/analyze_results.py) |
| Model backends (HF 4-bit, Ollama, Mock) | [`src/smart_cascade/backends.py`](../../src/smart_cascade/backends.py) |
| Statistical tests | [`src/smart_cascade/metrics.py`](../../src/smart_cascade/metrics.py) |
| Training (baseline vs bottleneck) | [`training/bottleneck_transformer.py`](../../training/bottleneck_transformer.py) |
| Evaluation (bits/byte, KV memory, FLOPs, latency) | [`training/evaluate_bottleneck.py`](../../training/evaluate_bottleneck.py) |
| HumanEval results | [`results/paper_reference/`](../../results/paper_reference/) |
| Trained weights, logs, metrics, figures | [`results/bottleneck_transformer/`](../../results/bottleneck_transformer/) |
| Simulated pipeline check | [`results/mock_check/`](../../results/mock_check/) |
| Unit tests | [`tests/`](../../tests/) |

## Reproduce

```bash
# HumanEval benchmark (CUDA GPU, or open the Colab notebook)
pip install -r requirements-gpu.txt
python scripts/run_benchmark.py --backend hf --out results/humaneval_hf
python scripts/analyze_results.py --run results/humaneval_hf

# Trained experiment (CPU, about 1 hour)
pip install -r requirements-train.txt
python training/bottleneck_transformer.py --model baseline   --steps 1500
python training/bottleneck_transformer.py --model bottleneck --steps 1500
python training/evaluate_bottleneck.py

# Tests
pytest -q
```

**Previous:** [Phase 2](../phase2_bottleneck/README.md) · **Next:** [Phase 4 – Demo](../phase4_demo/README.md)
