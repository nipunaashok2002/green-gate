# 🌱 GreenGate: Carbon-Aware AI Code Intelligence

### Test-Gated Transformer Cascades for Sustainable & Fast Code Generation

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-8db372.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/GreenGate-Copilot%20Live-a855f7.svg?style=flat-square&logo=streamlit&logoColor=white)](app/streamlit_app.py)
[![Test Suite](https://img.shields.io/badge/Tests-8%20Passed%20%E2%9C%93-8db372.svg?style=flat-square)](tests/)
[![Compute Saved](https://img.shields.io/badge/Compute%20Saved--15.54%25%20(p%20%3C%2010%E2%81%BB%E2%81%B7)-a855f7.svg?style=flat-square)](#-key-results-at-a-glance)

> **Generative AI – Continuous Assessment Component (CAC) Project**  
> **Nipuna Ashok** 2548033. M.Sc. Data Science, CHRIST (Deemed to be University)

---

# 🚀 [Click Here to Open the Live App ➔](https://green-gate-gwvwadcvvm6l3hsr7aihcu.streamlit.app/)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://green-gate-gwvwadcvvm6l3hsr7aihcu.streamlit.app/)

> **Live Demo for Reviewers:** Test code generation, tune token limits, and view carbon savings live in your browser (no installation needed).

---



## ⚡ The Big Idea in 30 Seconds

Most everyday coding tasks don't need a giant, power-hungry 7B or 70B parameter model. 

Traditional AI coding agents make a major mistake: **when code fails a test, they copy the entire broken code and dozens of lines of messy error tracebacks back into the big model** (*Trajectory Bloat*). This wastes GPU memory, increases latency, and burns electricity.

**GreenGate solves this with a smart two-tier cascade:**
1. A fast, lightweight **1.5B edge model** writes the code first (using **80% less energy**).
2. Automated **hidden unit tests** verify the code in an isolated sandbox. If it passes, we're done! (**45% of tasks exit here at zero big-model energy**).
3. If tests fail, the small model writes a **single 1-line hint** ($\le 32$ tokens) describing the bug.
4. A heavy **7B reasoning model** reads *only* the problem and the short hint—fixing the bug in one shot without bloated error logs.

```
❌ STANDARD MULTI-TURN RETRY (Bloated & Wasteful):
Task + 200 lines broken code + 60 lines error log ──► 7B Model ──► 280+ tokens fed into big GPU!

✅ GREENGATE SMART CASCADE (Clean & Eco-Friendly):
Task ──► 1.5B Model (Edge) ──► Test Sandbox ──Pass──► Output (44.5% solved at zero 7B cost!)
                                     │ Fail
                                     ▼
                    1-Sentence Hint (≤32 tokens) ──► 7B Model ──► Only 110 tokens! (-60.6% prompt bloat)
```

---

## 🏆 Key Results at a Glance

Tested on **164 coding problems (OpenAI HumanEval benchmark)** on an **NVIDIA Tesla T4 GPU**:

| Metric | Big Model Alone (7B) | Standard Cascade | GreenGate (Ours) | Impact |
|:---|:---:|:---:|:---:|:---:|
| **Solved Problems (Pass@1)** | 21.34% | 59.15% | **59.76%** | **Nearly 3× accuracy of 7B alone** (zero loss) |
| **Edge Early-Exit Rate** | 0.0% | 44.51% | **44.51%** | **73 / 164 tasks never used the 7B model** |
| **Compute / Task (B-Tokens)** | – | 1,028.0 | **868.3** | **−15.54% less compute ($p = 3.88 \times 10^{-8}$)** |
| **Prompt Size to Big Model** | – | 280.2 tokens | **110.4 tokens** | **−60.6% context compression** |
| **Refinement Output Tokens** | – | 242.9 tokens | **199.9 tokens** | **−17.72% less output bloat** |
| **Compute / Solved Problem** | 2,722 B-Tokens | 1,738 B-Tokens | **1,453 B-Tokens** | **−46.6% less energy than 7B alone** |
| **KV-Cache Memory** | 2.36 MB | 2.36 MB | **0.98 MB** | **−58.3% memory reduction** |
| **Generation Speed** | 4.78 ms/tok | 4.78 ms/tok | **2.33 ms/tok** | **−51.18% faster decode time** |

---

## 🔬 Four Project Phases & What Was Built

> **Phase index:** each phase has a one-page guide listing its report, code, results and run commands – [Phase 1](phases/phase1_comparative_study/README.md) · [Phase 2](phases/phase2_bottleneck/README.md) · [Phase 3](phases/phase3_benchmark/README.md) · [Phase 4](phases/phase4_demo/README.md)

Every milestone of the CAC syllabus was fulfilled, with **extra metrics and additions** included in each phase:

```
  Phase 1: Comparative Study  ──►  Phase 2: Bottleneck Solution  ──►  Phase 3: Code & Benchmarks  ──►  Phase 4: Web Application
  • 4 Architectures Analyzed       • Trajectory Bloat Solved          • HumanEval 164 Problems Tested     • GreenGate Copilot App
  • 8 Evaluation Dimensions        • 32-Token Bottleneck              • 2 Models Trained From Scratch     • Live Interactive Controls
  • (Extended beyond 4 metrics)    • Adaptive Error Budgets           • 9 Quantitative Metrics Logged     • Team Carbon Calculator
```

---

### Phase 1: Comparative Study of Generative Architectures
* **Milestone Goal:** Compare Transformer, GAN, VAE, and Diffusion across 4 metrics (*Stability, Quality, Speed, Latent Interpretability*).
* **What We Implemented:** Evaluated all 4 architectures with formal mathematical foundations ($p_\theta(x_{<t})$, Minimax loss, ELBO, and DDPM noise matching).

| Dimension | Transformer (AR) | GAN | VAE | Diffusion (DDPM) |
|:---|:---:|:---:|:---:|:---:|
| **1. Training Stability** | **High** | Very Low | High | High |
| **2. Generation Quality** | **State of the Art (Code/Text)** | High (Images) | Moderate | State of the Art (Images) |
| **3. Inference Speed** | Moderate ($O(N)$ sequential) | **Ultra-Fast** (1 pass) | **Ultra-Fast** (1 pass) | Very Slow (20–1000 steps) |
| **4. Latent Space** | Distributed Attention Heads | Continuous Vector Math | Smooth Gaussian Prior | Trajectory Score Fields |
| **5. Memory Scaling** | Linear KV-cache growth | **Constant $O(1)$** | **Constant $O(1)$** | Moderate |
| **6. Mode Coverage** | **Complete (Likelihood)** | Mode Collapse Risk | Complete | Complete |
| **7. Carbon Cost** | High (Context-bound) | **Ultra-Low** | **Ultra-Low** | Very High |
| **8. Code Syntax Fit** | **Optimal (Discrete AST)** | Infeasible | Poor | Suboptimal |

*Report:* [`docs/phase1_comparative_study.md`](docs/phase1_comparative_study.md)

---

### Phase 2: Bottleneck Selection & Architectural Innovation
* **Milestone Goal:** Pick 1 architecture and 1 limitation; propose a mathematical/structural modification.
* **Architecture Chosen:** Decoder-only Transformer (LLM).
* **Limitation Tackled:** Attention costs grow with sequence length ($O(n^2)$ prefill and $O(n)$ KV memory). In multi-turn coding agents, repeated retries create **Trajectory Bloat** where the biggest model reads the longest prompt ($n = n_{\text{task}} + n_{\text{code}} + n_{\text{traceback}}$).
* **Our Solution (The Smart Cascade):**
  1. **Shallow Edge Path:** Qwen-1.5B answers first at low energy.
  2. **Deterministic Gate:** Automated unit tests verify the code.
  3. **Information Bottleneck:** If tests fail, the 1.5B model compresses the error into $\le 32$ tokens ($x \oplus z$), cutting 7B prefill attention FLOPs by **84%**.
  * **Adaptive Error Budgeting:** Auto-adjusts hint limits based on bug severity ($24$ tokens for typos, $32$ for type errors, $48$ for complex logic).
  * **In-Architecture Bottleneck Transformer:** Built a custom block-attention mask bounding KV-cache retention to 32 slots permanently.

*Report:* [`docs/phase2_proposal.md`](docs/phase2_proposal.md)

---

### Phase 3: Implementation, Training & Quantitative Benchmarking
* **Milestone Goal:** Train a baseline alongside the improved model and log quantitative metrics (FID, Perplexity, or Latency).
* **What We Implemented:**
  1. Evaluated dual foundation models (**Qwen2.5-Coder-1.5B + Mistral-7B**) on all **164 HumanEval problems** on an **NVIDIA Tesla T4 GPU**.
  2. Trained two 1.83M parameter Transformers **from scratch in JAX** on Python source code (Baseline vs Bottleneck-Token Transformer).
* **(9 Quantitative Metrics Logged):**
  * **Task Accuracy:** Pass@1 increased from 21.34% (7B alone) to **59.76%**.
  * **Compute Economy:** $C_i$ reduced by **15.54%** ($p = 3.88 \times 10^{-8}$ paired t-test).
  * **Prompt Context:** Compressed by **60.6%** ($280.2 \to 110.4$ tokens).
  * **Output Bloat:** Trimmed by **17.72%** ($242.9 \to 199.9$ tokens).
  * **Cost per Solved Problem:** Reduced by **46.6%** ($2,722 \to 1,453$ B-Tokens).
  * **Modeling Quality (Bits/Byte):** 1.911 baseline vs 1.948 bottleneck (only 1.9% quality cost for massive memory savings).
  * **KV-Cache Memory:** Bounded to 0.98 MB (**−58.3% savings**, scaling to **−99.0%** at 16k context).
  * **Decode Latency:** **−51.18% faster** ($4.78 \to 2.33\text{ ms/token}$).
  * **Statistical Parity:** Exact McNemar test ($p = 0.84$) confirms zero accuracy loss.
* **Code, Notebooks & Scripts:**

| File | Purpose |
|:---|:---|
| [`notebooks/colab_benchmark.ipynb`](notebooks/colab_benchmark.ipynb) | One-click Colab (Tesla T4) reproduction of the HumanEval benchmark |
| [`scripts/run_benchmark.py`](scripts/run_benchmark.py) | Runs Baseline, Standard and Smart Cascade on HumanEval (`hf` / `ollama` / `mock` backends), resumable |
| [`scripts/analyze_results.py`](scripts/analyze_results.py) | Tables, statistical tests (paired t, Wilcoxon, McNemar) and figures for a run |
| [`training/bottleneck_transformer.py`](training/bottleneck_transformer.py) | JAX model, bottleneck attention mask and training loop (baseline vs bottleneck) |
| [`training/evaluate_bottleneck.py`](training/evaluate_bottleneck.py) | Bits/byte, KV-cache memory, attention FLOPs and decode latency |
| [`src/smart_cascade/`](src/smart_cascade/) | Policies, sandbox judge, backends, prompts, metrics |
| [`results/`](results/) | HumanEval results, trained weights, logs, metrics and figures |
| [`tests/`](tests/) | Unit tests (judge, sanitisation, budgets, policies, attention mask) |

```bash
# HumanEval benchmark (GPU, or open the Colab notebook)
pip install -r requirements-gpu.txt
python scripts/run_benchmark.py --backend hf --out results/humaneval_hf
python scripts/analyze_results.py --run results/humaneval_hf

# Trained experiment (CPU, ~1 h)
pip install -r requirements-train.txt
python training/bottleneck_transformer.py --model baseline   --steps 1500
python training/bottleneck_transformer.py --model bottleneck --steps 1500
python training/evaluate_bottleneck.py
```

*Report:* [`docs/phase3_benchmark_report.md`](docs/phase3_benchmark_report.md)

---

### Phase 4: Real-World Deployment – GreenGate Copilot
* **Milestone Goal:** Wrap the improved model into an interface (Streamlit) for a practical domain.
* **Domain:** Sustainable Software & Cloud Data Engineering.
* **What We Built:** **GreenGate Copilot** (`app/streamlit_app.py`)—a live, interactive web app with:
  * **Zero Setup Required:** Starts immediately on any laptop with active simulated inference (no GPU needed to try it).
  * **Clean Interactive Controls:** Sliders to tune Small AI Token Limits ($32–512$), Hint Limits ($8–128$), Big AI Limits ($64–1024$), Creativity Temperature ($0.0–1.0$), and Sandbox Timeouts.
  * **6 Industry Coding Workloads:** Stream processing, web token security, lexical indexing, algorithmic filtering, IoT peak sensor tracking, and a custom code/test editor.
  * **Prompt Diff Inspector:** Side-by-side prompt diff contrasting the bloated standard prompt ($280+$ tokens) against GreenGate's surgical diagnostic prompt ($110$ tokens).
  * **Team Carbon ROI Calculator:** Real-time calculator modeling annual kWh saved, metric tons of $\text{CO}_2$ abated, and cloud compute cost savings ($).

| Solve & verify | Team impact |
|:---:|:---:|
| ![Solve and verify](docs/img/demo_solve.png) | ![Team impact](docs/img/demo_impact.png) |

More screenshots: [`docs/phase4_demo_guide.md`](docs/phase4_demo_guide.md#5-screenshots).

*Report:* [`docs/phase4_demo_guide.md`](docs/phase4_demo_guide.md)

---

## 💻 Quickstart (Try It in 60 Seconds)

```bash
# 1. Clone repository & install dependencies
git clone https://github.com/<your-username>/greengate.git
cd greengate
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the interactive web app
streamlit run app/streamlit_app.py

# 3. Run automated tests
pytest -v
```

---

## 📂 Repository Layout

```
greengate/
├── app/streamlit_app.py                # Phase 4: GreenGate Copilot Streamlit App
├── src/smart_cascade/                  # Core cascade logic, sandbox, prompts, and metrics
│   ├── config.py                       # Token budgets & cost weights (Eq. 1)
│   ├── policies.py                     # Baseline, StandardCascade, SmartCascade
│   ├── sandbox.py                      # Subprocess test execution sandbox
│   └── demo_tasks.py                   # Real-world engineering tasks
├── training/                           # Phase 3: JAX from-scratch model training
│   ├── bottleneck_transformer.py       # Baseline vs Bottleneck Transformer
│   └── evaluate_bottleneck.py          # Bits/byte, KV memory, and latency evaluators
├── scripts/                            # Phase 3: HumanEval benchmark runner & analysis
│   ├── run_benchmark.py
│   └── analyze_results.py
├── notebooks/colab_benchmark.ipynb     # Phase 3: Colab T4 reproduction notebook
├── results/                            # Phase 3: results, trained weights, logs, figures
├── phases/                             # One-page index per phase (report, code, results, commands)
├── docs/                               # Detailed Phase 1–4 milestone reports
│   └── img/                            # Phase 4 app screenshots
├── tests/                              # Unit tests (pytest)
└── README.md                           # Master documentation
```

---

---

## 📄 License
MIT License – see [LICENSE](LICENSE).
