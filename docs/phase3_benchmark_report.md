# Phase 3 – Implementation and Benchmarking

**Project: GreenGate** – *Every Token Counts – Test-Gated Transformer Cascades with KV-Lean Attention Bottlenecks for Carbon-Aware Code Generation*

## 1. What was implemented

| Component | File | Notes |
|---|---|---|
| Baseline policy (7B only, single pass) | `src/smart_cascade/policies.py` → `Baseline` | Budget 384 output tokens |
| Standard Cascade (comparison) | `StandardCascade` | Forwards task + failed code + raw traceback |
| **Smart Cascade (improved model)** | `SmartCascade` | 1.5B summary ≤32 tok → 7B sees task + diagnosis only |
| Execution judge | `src/smart_cascade/sandbox.py` | Isolated `python -I` subprocess, 5 s hard limit, sanitised errors |
| Backends | `src/smart_cascade/backends.py` | HF 4-bit NF4 (experiment setup), Ollama (laptop), Mock (offline checks) |
| Metrics & statistics | `src/smart_cascade/metrics.py` | Pass@1 + t-CI, paired t-test, Wilcoxon, exact McNemar |
| Benchmark runner | `scripts/run_benchmark.py` | Resumable; writes `results.csv` + full `traces.jsonl` |
| Analysis & figures | `scripts/analyze_results.py` | `summary.md`, `stats.json`, 5 figures |
| GPU notebook | `notebooks/colab_benchmark.ipynb` | One-click Colab T4 reproduction |
| Unit tests | `tests/` | Judge, sanitisation, timeout, budgets, policies, bottleneck attention mask |
| **Trained models: baseline vs Bottleneck-Token Transformer** | `training/bottleneck_transformer.py` | JAX, trained from scratch on CPU (§3) |
| Evaluation of the trained models | `training/evaluate_bottleneck.py` | Bits/byte, KV-cache memory, attention FLOPs, KV-cached decode latency |

**Models.** Qwen2.5-Coder-1.5B-Instruct (cheap, $W_c=1.5$) and Mistral-7B-Instruct-v0.2 (expensive, $W_e=7.0$), 4-bit NF4 via bitsandbytes, greedy decoding.

**Dataset.** OpenAI HumanEval, 164 Python tasks, hidden unit tests.

**Metrics logged per task.** pass/fail, escalated, first error type, cheap/expensive input and output tokens, tokens sent to the 7B model, refinement output tokens, B-Tokens (input+output and output-only), wall-clock latency.

> The brief lists FID, Perplexity or Inference Latency as example metrics. FID is for images and perplexity is not meaningful for a pass/fail code task, so this project uses **Pass@1** (quality), **B-Token compute** and **tokens sent to the 7B model** (cost), and **inference latency** (speed).

## 2. Experimental results (HumanEval, 164 tasks, Tesla T4)

Setup: Qwen2.5-Coder-1.5B-Instruct → Mistral-7B-Instruct-v0.2, 4-bit NF4, greedy decoding, 5 s execution limit, budgets 128 / 32 / 384. These results are also published in Ashok, George and Singh, IEEE 2026 [1].

### 2.1 Accuracy

| Policy | Pass@1 | 95% CI (t) |
|---|---|---|
| Baseline (Mistral-7B only) | 21.34% | [15.0%, 27.7%] |
| Standard Cascade | 59.15% | [51.5%, 66.7%] |
| **Smart Cascade** | **59.76%** | [52.2%, 67.3%] |

- 73 / 164 tasks were solved by Qwen-1.5B alone at low cost; 91 were escalated.
- Of the 91 escalated tasks, the Standard Cascade recovered 24 and the Smart Cascade 25.
- The confidence intervals overlap almost completely: **compression did not reduce accuracy** (H3).
- Both cascades nearly triple the accuracy of the 7B model alone (H4).

### 2.2 Tokens and compute

| Metric | Standard | Smart | Change |
|---|---|---|---|
| Refinement output tokens (mean ± sd) | 242.9 ± 68.9 | 199.9 ± 69.0 | **−17.72%** |
| Compute per task (B-Tokens) | 1028.0 | 868.3 | **−15.54%** (paired t, p = 3.88×10⁻⁸) |
| Compute per **solved** task | 1,738 | 1,453 | −16.4% |
| Baseline compute per solved task | 2,722 | – | Smart uses ≈47% less |

Escalated failures were dominated by `SyntaxError` (40 tasks, 44.0%) and `NameError` (21 tasks, 23.1%) – exactly the errors whose raw tracebacks are long but whose fix is one sentence.

### 2.3 Interpretation

The improvement holds on both sides of the cost equation. The 7B model reads less (no traceback, no failed code) and also writes less, because a precise diagnosis removes the need for exploratory reasoning. Accuracy is unchanged, so the saving is free.

## 3. Trained experiment: baseline vs Bottleneck-Token Transformer

This experiment trains two Transformers from scratch with identical data, size, optimiser and number of steps. The only difference is the architectural modification from Phase 2 §7: 16 learned bottleneck tokens and the bottleneck attention mask.

### 3.1 Setup

| | |
|---|---|
| Task | Byte-level next-token prediction on Python source code: read 256 bytes of context, predict the next 128 bytes |
| Data | CPython 3.13 standard library, split **by file** (90 / 5 / 5): 8.6 MB train, 0.45 MB validation, 1.2 MB test |
| Models | 4 layers, width 192, 4 heads, RoPE; 1.83 M parameters each (bottleneck model +3,072) |
| Training | AdamW (β = 0.9 / 0.95, weight decay 0.1), 200-step warm-up + cosine decay, peak LR 1e-3, batch 16, 1,500 steps, gradient clipping 1.0 |
| Hardware / time | 2-core CPU, JAX 0.12: 25.9 min (baseline), 27.0 min (bottleneck) |
| Evaluation | 1,024 held-out test windows; quality on the 128 target bytes |

### 3.2 Results

| Setting | Context slots kept | Bits/byte (95% CI) | Perplexity | KV-cache (MB, fp32) | Attention MFLOPs |
|---|---|---|---|---|---|
| Baseline, full context | 256 | **1.911** [1.875, 1.948] | 3.76 | 2.36 | 126.0 |
| Baseline, context cut to last 32 bytes | 32 | 1.935 [1.898, 1.972] | 3.82 | 0.98 | 37.9 |
| **Bottleneck-Token Transformer** (16 learned + last 16 bytes) | 32 | 1.949 [1.911, 1.986] | 3.86 | **0.98** | **37.9** |

**Efficiency vs the full-context baseline** (same generation of 128 tokens):

| Metric | Full context | Bottleneck | Change |
|---|---|---|---|
| KV-cache entries per layer | 384 | 160 | **−58.3%** |
| Attention FLOPs while generating | 126.0 M | 37.9 M | **−69.9%** |
| Measured decode latency (KV-cached, batch 8, CPU) | 4.78 ms/token | 2.33 ms/token | **−51.2%** |
| Quality (bits/byte, lower is better) | 1.911 | 1.949 | +2.0% |

Figures: `results/bottleneck_transformer/figures/` – `training_curves.png`, `quality_vs_memory.png`, `efficiency.png`.

### 3.3 What the results show

1. **The modification works as an efficiency mechanism.** The bottleneck model generates with 58% less KV-cache memory, 70% fewer attention FLOPs and about half the per-token latency, for a 2.0% quality cost against the full-context baseline. The latency gain was measured, not just computed.
2. **The memory saving grows with context length.** Because the cache stays at $K+W+|S|$ entries no matter how long the context is, the same settings would cut KV memory by 86% at a 1,024-token context, 96% at 4,096 and 99% at 16,384 (computed, not measured).
3. **Honest comparison: on this task, simply keeping the most recent bytes was slightly better.** At the same 32-slot budget, the baseline with its context cut to the last 32 bytes scored 1.935 vs 1.949 for the bottleneck model (paired t-test p = 5×10⁻⁷; the bottleneck model was better on 44% of windows). The truncation curve explains why: going from 32 to 256 context bytes improves the baseline by only 0.024 bits/byte. In byte-level code, the next byte depends mostly on the last few bytes, so there is little long-range information for the summary tokens to add, and 16 recent bytes are worth more than 16 summaries.
4. **Design iteration.** The first layout put the bottleneck tokens between the recent bytes and the targets. That broke the local relative positions in RoPE and scored 1.964. Moving the tokens before the recent window improved it to 1.949 (archived in `results/bottleneck_transformer/v1_naive_layout/`).

**Interpretation for the project.** Learned compression pays off when the information to keep is *long-range and semantic* rather than local. That is exactly the situation the Smart Cascade handles at the system level: the root cause of a failed program is a long-range, semantic fact, which a one-line diagnosis keeps and simple truncation would lose. The natural next experiment is the same architecture on a task with long-range dependencies (multi-turn repair traces, repository-level code) and with larger models.

## 4. Reproducing the results

```bash
# GPU (Colab T4 or any CUDA GPU)
pip install -r requirements-gpu.txt
huggingface-cli login            # accept the Mistral-7B-Instruct-v0.2 licence first
python scripts/run_benchmark.py --backend hf --out results/humaneval_hf
python scripts/analyze_results.py --run results/humaneval_hf
```

or open `notebooks/colab_benchmark.ipynb` in Colab. Ollama also works on a laptop (`--backend ollama`).

The trained-architecture experiment (§3) runs on any CPU or Apple Silicon laptop in about an hour:

```bash
pip install -r requirements-train.txt
python training/bottleneck_transformer.py --model baseline   --steps 1500
python training/bottleneck_transformer.py --model bottleneck --steps 1500
python training/evaluate_bottleneck.py
```

The corpus is the standard library of the Python running the script, so numbers shift slightly with other Python versions.

Each run folder gets `results.csv` (one row per task and policy), `traces.jsonl` (every prompt, output, verdict and token count), `summary.md` and `stats.json` (the tables and tests above), and `figures/`.

## 5. Pipeline check included in the repository

`results/mock_check/` is a **simulated** run on the five built-in lab tasks (`--backend mock --dataset demo`). Model replies are canned, so it says nothing about model quality. It only shows that the full pipeline – code execution, judging, leakage masking, token accounting, statistics and figures – runs end to end. In that run the Smart Cascade sent 40% fewer tokens to the 7B model on escalated tasks.

## 6. Limitations

- One benchmark (HumanEval) and one model pair, under 4-bit quantisation.
- B-Tokens are a model-size-weighted proxy for compute, not measured GPU energy.
- The fixed 32-token summary can lose context on hard logic errors – addressed by the adaptive bottleneck width (Phase 2 §6).
- KV-cache compression in the 7B model's attention is proposed but not yet evaluated (Phase 2 §8).
- The trained Bottleneck-Token Transformer is small (1.8 M parameters, 1,500 steps) and was tested on a task with mostly local dependencies; its quality benefit over truncation still needs a long-range task to show.
- Next steps: MBPP, DS-1000, SWE-bench; other cheap models (DeepSeek-Coder-1.3B, Phi-2, CodeLlama-7B); multi-step cascades.

## References

1. N. Ashok, J. George, M. Singh, "An Efficient LLM Agent Framework for Cost Optimization through Token Optimization and Trajectory Reduction," IEEE, 2026.
2. J. Mu, X. L. Li, N. Goodman, "Learning to Compress Prompts with Gist Tokens," *NeurIPS*, 2023.
