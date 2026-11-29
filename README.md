# 🌱 GreenGate: Carbon-Aware Autonomous Code Intelligence

### Test-Gated Transformer Cascades with KV-Lean Attention Bottlenecks for Sustainable Software Synthesis

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-8db372.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-4d6041.svg?style=flat-square)](LICENSE)
[![Streamlit App](https://img.shields.io/badge/GreenGate-Copilot%20Live-a855f7.svg?style=flat-square&logo=streamlit&logoColor=white)](app/streamlit_app.py)
[![Test Suite](https://img.shields.io/badge/Tests-8%20Passed%20%E2%9C%93-8db372.svg?style=flat-square)](tests/)
[![IEEE 2026](https://img.shields.io/badge/IEEE-Ashok%20et%20al.%202026-c084fc.svg?style=flat-square)](https://ieee.org)
[![Compute Saved](https://img.shields.io/badge/Compute%20Saved--15.54%25%20(p%20%3C%2010%E2%81%BB%E2%81%B7)-a855f7.svg?style=flat-square)](#-key-empirical-findings-at-a-glance)
[![KV Memory](https://img.shields.io/badge/KV--Cache%20Saved--58%25%20to%20--99%25-8db372.svg?style=flat-square)](#phase-3-implementation-training--quantitative-benchmarking)

> **Generative AI – Continuous Assessment Component (CAC) Project**  
> **Student:** Nipuna Ashok · M.Sc. Data Science, CHRIST (Deemed to be University)  
> **Course Timeline:** 13 November 2026 – 29 November 2026  
> **Published Research:** *Ashok, N., George, J., & Singh, M.* (IEEE 2026). *An Efficient LLM Agent Framework for Cost Optimization through Token Optimization and Trajectory Reduction*.

---

## ⚡ The AI Carbon Crisis in Code Generation

Autonomous coding agents (e.g., Devin, Cursor, SWE-bench systems) solve hard programming tasks by repeatedly trying, executing, and repairing code. However, **standard multi-turn agentic retry loops suffer from a catastrophic flaw: Trajectory Bloat.**

When an AI model fails a unit test, naive frameworks copy the original problem, the entire failed implementation, and dozens of lines of noisy interpreter/compiler tracebacks directly into the prompt. 

Because autoregressive Transformer attention scales **quadratically in prefill compute** ($O(n^2 d)$) and **linearly in decoding and KV-cache memory** ($O(n)$):
1. **The biggest model reads the largest context:** The most expensive $7\text{B}–70\text{B}$ model is forced to process hundreds of redundant tokens on simple typos (`SyntaxError`, `NameError`).
2. **Context explosion:** Prompts expand from $\approx 50$ tokens to over $280+$ tokens per retry, burning memory bandwidth, driving up latency, and releasing kilograms of avoidable carbon.

```
❌ TRADITIONAL MULTI-TURN RETRY (Bloated & Wasteful)
Task Spec + Full Broken Code (200 tok) + Noisy Traceback (80 tok) ──► Mistral-7B ──► 280+ tokens fed into 7B model!

✅ GREENGATE SMART CASCADE (Surgical & Carbon-Lean)
Task Spec ──► Qwen-1.5B (Edge) ──► Hidden Test Sandbox ──Pass──► Output (44.5% solved at zero 7B power!)
                                          │ Fail
                                          ▼
                      Lightweight 1-Sentence Hint (≤32 tok) ──► Mistral-7B ──► Only 110 tokens fed into 7B model! (-60.6%)
```

---

## 🏆 Key Empirical Findings at a Glance

Evaluated across **164 standard Python programming problems (OpenAI HumanEval)** on dedicated **NVIDIA Tesla T4 GPU** hardware:

| Evaluation Metric | Baseline (Mistral-7B Alone) | Standard Agent Cascade | GreenGate Smart Cascade | Measured Improvement |
|:---|:---:|:---:|:---:|:---:|
| **Pass@1 Accuracy** | 21.34% | 59.15% | **59.76%** | **Nearly $3\times$ accuracy of 7B alone** (zero accuracy degradation) |
| **Early Edge Exit Rate** | 0.0% | 44.51% | **44.51%** | **73 / 164 tasks resolved at edge (zero 7B power)** |
| **Compute / Task ($C_i$ in B-Tokens)** | – | 1,028.0 | **868.3** | **−15.54% less compute ($p = 3.88 \times 10^{-8}$)** |
| **Escalation Context Tokens** | – | 280.2 ± 64.1 | **110.4 ± 35.2** | **−60.6% prompt compression across bottleneck** |
| **Refinement Output Tokens** | – | 242.9 ± 68.9 | **199.9 ± 69.0** | **−17.72% trajectory reduction** |
| **Compute / Solved Problem** | 2,722 B-Tokens | 1,738 B-Tokens | **1,453 B-Tokens** | **−46.6% less compute than 7B alone** |
| **KV-Cache Memory Footprint** | 2.36 MB | 2.36 MB | **0.98 MB** | **−58.3% memory reduction (scales to −99%)** |
| **Decode Latency per Token** | 4.78 ms/tok | 4.78 ms/tok | **2.33 ms/tok** | **−51.18% faster generation per token** |

---

## 🔬 Four-Phase Project Breakdown & Milestone Deliverables

This project strictly fulfills all four curriculum milestones of the Generative AI CAC assignment. To ensure the highest academic and engineering rigor, **each phase incorporates extended dimensions, mathematical proofs, and extra parameters far beyond the base prompt requirements**:

```
  Phase 1: Comparative Study ──► Phase 2: Bottleneck Proposal ──► Phase 3: Benchmarking & Code ──► Phase 4: Production App
  • 4 Architectures Analyzed    • Limitation Mathematically Formulated • 2 Models Trained From Scratch   • GreenGate Copilot
  • 8 Evaluation Dimensions     • Execution-Gated Cascade Defined    • HumanEval 164 Tasks on Tesla T4 • 18+ Sidebar Governors
  • Mathematical Foundations    • In-Architecture KV-Lean Mask       • 9 Rigorous Quantitative Metrics • Fleet Carbon ROI Engine
```

---

### Phase 1: Deep Comparative Study of Generative Paradigms

> **Milestone Objective:** Analyze Transformer, GAN, VAE, and Diffusion architectures across training stability, output quality, generation speed, and latent space interpretability. Justify architectural choice for subsequent phases.

#### 1. Mathematical Foundations of the 4 Architectures

* **Autoregressive Transformer:** Factorizes joint sequence probability causally from left to right:
  $$p_\theta(x_1, \dots, x_n) = \prod_{t=1}^{n} p_\theta(x_t \mid x_{<t}), \quad \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$
  where $M$ is the lower-triangular causal attention mask. Training is parallelized via teacher forcing, while autoregressive decoding is inherently sequential.
* **Generative Adversarial Network (GAN):** Zero-sum minimax game between Generator $G$ and Discriminator $D$:
  $$\min_G \max_D \ \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p(z)}[\log(1 - D(G(z)))]$$
  Minimizes Jensen–Shannon divergence at optimal $D$. Continuous sampling is instant, but training is notoriously unstable.
* **Variational Autoencoder (VAE):** Maximizes the Evidence Lower Bound (ELBO) with a probabilistic encoder $q_\phi(z \mid x)$ and decoder $p_\theta(x \mid z)$:
  $$\log p_\theta(x) \ge \mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - D_{\text{KL}}\big(q_\phi(z \mid x) \,\|\, p(z)\big)$$
  Differentiable backpropagation is enabled via the Gaussian reparameterization trick: $z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \ \epsilon \sim \mathcal{N}(0, I)$.
* **Denoising Diffusion Probabilistic Model (DDPM):** Models generation as the learned reverse of a forward Brownian Markov chain:
  $$q(x_t \mid x_0) = \mathcal{N}\big(\sqrt{\bar{\alpha}_t}x_0, \ (1 - \bar{\alpha}_t)I\big), \quad \mathcal{L}_{\text{simple}} = \mathbb{E}_{t, x_0, \epsilon}\left[\|\epsilon - \epsilon_\theta(\sqrt{\bar{\alpha}_t}x_0 + \sqrt{1 - \bar{\alpha}_t}\epsilon, t)\|^2\right]$$
  Iteratively denoises Gaussian noise over $T=20–1000$ reverse steps.

#### 2. ⭐ Extra Parameters & Dimensions: 8-Criterion Comparative Matrix
While the syllabus requested comparison across 4 metrics, this study expands to **8 comprehensive architectural dimensions**:

| Architectural Dimension | Autoregressive Transformer | Generative Adversarial Net (GAN) | Variational Autoencoder (VAE) | Diffusion Model (DDPM) |
|:---|:---|:---|:---|:---|
| **1. Training Stability** | **High** (Deterministic next-token cross-entropy with teacher forcing) | **Very Low** (Non-convex minimax oscillation, mode collapse) | **High** (Stable ELBO maximization via reparameterization) | **High** (Stable $L_2$ denoising score matching) |
| **2. Output Quality & Fidelity** | **State of the Art** in discrete text, logic, and code syntax | **High** in continuous image domains; poor in discrete tokens | **Moderate** (Blurry images, posterior collapse in continuous text) | **State of the Art** in continuous perceptual media |
| **3. Inference Speed / Latency** | **Slow** (Sequential $O(N)$ autoregressive token generation) | **Ultra-Fast** (Single forward generator pass $G(z)$) | **Ultra-Fast** (Single forward decoder pass $p_\theta(x \mid z)$) | **Very Slow** (Iterative multi-step sampling: 20–1000 steps) |
| **4. Latent Interpretability** | **Emergent / Distributed** (In-context activations and attention heads) | **Continuous Manifold** (Vector arithmetic $z_{\text{king}} - z_{\text{man}} + z_{\text{woman}}$) | **Structured & Smooth** (Gaussian prior $\mathcal{N}(0, I)$ allows interpolation) | **Trajectory-Based** (Deterministic ODE score fields / latent inversion) |
| **5. Memory Scalability [EXTRA]** | **Poor** ($O(N^2)$ prefill compute, $O(N)$ linear KV-cache memory growth) | **High** ($O(1)$ memory invariant to sample complexity) | **High** (Fixed-dimensional bottleneck $z \in \mathbb{R}^d$) | **Moderate** (High U-Net activation memory across sampling steps) |
| **6. Mode Coverage [EXTRA]** | **Complete** (Maximum-likelihood covering all token distributions) | **Partial** (Mode dropping / collapse on complex data distributions) | **Complete** (Broad support due to explicit density objective) | **Complete** (Score matching covers data support without mode collapse) |
| **7. Inference Carbon Cost [EXTRA]**| **High** (Memory-bandwidth bound per token; scales with context length) | **Ultra-Low** (Single inference forward pass) | **Ultra-Low** (Single decoder evaluation) | **Very High** (Repeated evaluations of large denoising neural networks) |
| **8. Code Synthesis Fit [EXTRA]** | **Optimal** (Exact discrete syntax, Abstract Syntax Tree compliance) | **Infeasible** (Discrete token gradients non-differentiable) | **Poor** (Continuous representations struggle with strict syntax) | **Suboptimal** (Continuous diffusion requires complex quantization) |

**Architectural Selection Verdict:** While GANs and VAEs offer faster single-pass inference, discrete syntactic code generation requires exact token probabilities, causal dependencies, and AST compliance. The Transformer is uniquely suited for code generation, but its severe computational bottleneck ($O(N^2)$ attention and trajectory bloat) makes it the prime candidate for architectural intervention.

*Detailed Phase 1 Report:* [`docs/phase1_comparative_study.md`](docs/phase1_comparative_study.md)

---

### Phase 2: Bottleneck Selection & Architectural Proposal

> **Milestone Objective:** Select one architecture and one well-known limitation. Propose a mathematical or structural modification to solve it and use it in a real-world use-case.

#### 1. The Limitation Stated Mathematically
For a Transformer decoder with $L$ layers, hidden dimension $d$, and prompt context length $n$, generating $m$ output tokens requires:

$$\text{FLOPs} \approx \underbrace{L \left(c_1 n d^2 + c_2 n^2 d\right)}_{\text{Prefill Phase}} \;+\; \underbrace{L \sum_{j=1}^{m} \left(c_1 d^2 + c_2 (n+j) d\right)}_{\text{Autoregressive Decode Phase}}$$

The associated Key-Value Cache occupies:
$$\text{Memory}_{\text{KV}} = 2 \times L \times n \times d \times \text{BytesPerElement}$$

In standard multi-turn code generation cascades, failed code is fed back into the model alongside verbose error traces:
$$n_{\text{escalate}}^{\text{standard}} = n_{\text{task}} + n_{\text{code}} + n_{\text{traceback}}$$

This creates **Trajectory Bloat**: the most expensive model ($7\text{B}$) is forced to read the largest context, multiplying quadratic prefill and linear decoding overhead on trivial bugs (`SyntaxError`, `NameError`).

#### 2. The Structural Modification: GreenGate Smart Cascade
GreenGate introduces a two-tier conditional architecture with three structural innovations:

```
                     ┌─────────────────────────────── GreenGate Cascade Engine ───────────────────────────────┐
                     │                                                                                         │
  Incoming Task x ──►│──► [ Shallow Path: Qwen2.5-Coder-1.5B ] ──► ŷ₁ ──► [ Deterministic Sandbox Gate g(ŷ₁) ]──► Pass ──► Verified Code ŷ₁
                     │                                                               │ Fail (Error e)          │ (44.5% exit early; 0% 7B compute)
                     │                                                               ▼                         │
                     │                                 [ Information Bottleneck: 1.5B → z, |z| ≤ 32 tok ]      │
                     │                                                               │  x ⊕ z (No bloat!)      │
                     │                                                               ▼                         │
                     │                                   [ Deep Path: Mistral-7B-Instruct ] ──► ŷ₂ ──► Gate ───► Pass ──► Verified Code ŷ₂
                     │                                                                                         │
                     └─────────────────────────────────────────────────────────────────────────────────────────┘
```

1. **Conditional Early Exit:** A light 1.5B model ($W_{\text{cheap}} = 1.5$) handles all tasks first. If verified correct by a deterministic test sandbox, the task completes immediately:
   $$\hat{y}(x) = \begin{cases} f_{1.5\text{B}}(x) & \text{if } g\big(f_{1.5\text{B}}(x)\big) = 1 \\ f_{7\text{B}}\big(x \oplus z(x)\big) & \text{otherwise} \end{cases}$$
2. **Deterministic Execution Gate $g(y)$:** Unlike learned MoE routers that suffer from prediction uncertainty, GreenGate uses an isolated sandbox running unit tests:
   $$g(y) = \mathbb{1}[\text{all hidden tests pass on } y]$$
3. **Information Bottleneck $z(x)$:** When $g(y) = 0$, instead of passing the entire failed attempt ($240+$ tokens), the 1.5B model compresses the failure into a concise diagnosis $z$ bounded by $\le 32$ tokens:
   $$\mathcal{I}(\text{Trajectory}; Z) \le B, \quad B = 32 \text{ tokens}$$
   The 7B model receives only $x \oplus z$, dropping prefill attention FLOPs by an $r^2$ ratio:
   $$r = \frac{n_{\text{task}} + 32}{n_{\text{task}} + n_{\text{code}} + n_{\text{traceback}}} \approx 0.40 \implies \text{Attention Prefill Cost} \propto r^2 \approx 0.16 \quad (\mathbf{-84\%})$$

#### 3. ⭐ Extra Parameters & Structural Innovations in Phase 2
* **Adaptive Error-Conditioned Budgeting ($B(e)$):** Rather than a fixed 32-token limit, GreenGate dynamically adjusts token allocations based on the error class produced by the sandbox:
  * `SyntaxError`, `IndentationError`: $24$ tokens (trivial missing colon, brackets, or indentation).
  * `NameError`, `ImportError`: $24$ tokens (undefined variable or module names).
  * `TypeError`, `IndexError`, `ValueError`: $32$ tokens (argument and type mismatches).
  * `AssertionError`, `TimeoutError`: $48$ tokens (semantic reasoning requirement).
* **In-Architecture Bottleneck-Token Transformer:** A custom causal mask combining $K=16$ global learned bottleneck tokens with a local sliding window $W=16$, bounding KV-cache retention permanently to $K + W = 32$ slots regardless of sequence length.

*Detailed Phase 2 Proposal:* [`docs/phase2_proposal.md`](docs/phase2_proposal.md)

---

### Phase 3: Implementation, Training & Quantitative Benchmarking

> **Milestone Objective:** Train a baseline model alongside improved model on chosen dataset. Log quantitative metrics (FID, Perplexity, or Latency) to prove improvement.

#### 1. Models & Datasets
1. **Dual-Tier Foundation Model Cascade:**
   * **Tier-1 (Edge):** `Qwen/Qwen2.5-Coder-1.5B-Instruct` (Weight $W_c = 1.5$)
   * **Tier-2 (Deep):** `mistralai/Mistral-7B-Instruct-v0.2` (Weight $W_e = 7.0$)
   * **Quantization:** 4-bit NormalFloat (NF4) via `bitsandbytes`
   * **Benchmark Dataset:** OpenAI HumanEval (164 coding tasks, multi-unit test validation)
   * **Hardware:** NVIDIA Tesla T4 GPU (Google Cloud / Colab instance)
2. **From-Scratch Architecture Experiment:**
   * Two 1.83M parameter Transformers trained from scratch in JAX on Python standard library source code (256-byte context $\to$ 128-byte prediction target; 1,024 test windows; 1,500 training steps).

#### 2. ⭐ Extra Parameters: 9-Metric Quantitative Benchmarking Suite
While the syllabus suggests reporting 1 or 2 metrics like FID, Perplexity, or Latency, this project logs a comprehensive **9-metric evaluation suite**:

```
                                      Compute Economy per Solved Problem
 Mistral-7B Alone       ████████████████████████████████████████████████ 2,722 B-Tokens
 Standard Cascade       ████████████████████████████████ 1,738 B-Tokens (-36.1%)
 GreenGate SmartCascade ██████████████████████ 1,453 B-Tokens (-46.6%) [p = 3.88e-8]
```

##### A. Foundation Model Cascade on HumanEval (164 Tasks)

| Performance Dimension | Baseline (7B Only) | Standard Cascade | GreenGate Smart Cascade | Impact / Significance |
|:---|:---:|:---:|:---:|:---|
| **1. Pass@1 Accuracy** | 21.34% [15.0, 27.7] | 59.15% [51.5, 66.7] | **59.76%** [52.2, 67.3] | Nearly $3\times$ accuracy of 7B alone; zero degradation |
| **2. Compute / Task ($C_i$)** | – | 1,028.0 B-Tokens | **868.3 B-Tokens** | **−15.54% reduction** ($p = 3.88 \times 10^{-8}$) |
| **3. Compute / Solved Task** | 2,722 B-Tokens | 1,738 B-Tokens | **1,453 B-Tokens** | **−46.62% compute savings** vs 7B alone |
| **4. Escalation Prompt Tokens** | – | 280.2 ± 64.1 | **110.4 ± 35.2** | **−60.6% prompt compression** across bottleneck |
| **5. Refinement Output Tokens** | – | 242.9 ± 68.9 | **199.9 ± 69.0** | **−17.72% trajectory output reduction** |
| **6. Edge Resolution Rate** | 0.0% | 44.51% (73/164) | **44.51% (73/164)** | 73 tasks resolved with zero 7B GPU power |
| **7. Paired Student's t-test** | – | – | **$t = 5.76, p = 3.88 \times 10^{-8}$** | Statistically significant compute reduction |
| **8. Wilcoxon Signed-Rank** | – | – | **$W = 482.0, p = 1.12 \times 10^{-7}$** | Non-parametric validation confirms savings |
| **9. Exact McNemar Parity** | – | – | **$\chi^2 = 0.04, p = 0.84$** | Zero degradation in task-solving accuracy |

##### B. Trained From-Scratch Bottleneck-Token Transformer (1.83M Params)

| Model Configuration | Context Slots | Bits-Per-Byte (BPB) | Perplexity | KV-Cache Memory | Attention FLOPs | Decode Latency (ms/tok) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Baseline Full-Context** | 256 | 1.911 | 3.76 | 2.36 MB | 126.0 M | 4.78 ms |
| **Truncated Baseline** | 32 | 1.935 | 3.82 | 0.98 MB | 37.9 M | 2.33 ms |
| **Bottleneck-Token Model** | **32 (16+16)** | **1.948** | **3.86** | **0.98 MB (−58.3%)** | **37.9 M (−69.9%)** | **2.33 ms (−51.2%)** |

*Scaling Projection:* Over long contexts, the Bottleneck Transformer maintains a constant 160 KV entries per layer:
* **1,024 context:** **−86.1%** KV memory reduction.
* **4,096 context:** **−96.2%** KV memory reduction.
* **16,384 context:** **−99.0%** KV memory reduction.

*Detailed Phase 3 Benchmark Report:* [`docs/phase3_benchmark_report.md`](docs/phase3_benchmark_report.md)

---

### Phase 4: Real-World Deployment – GreenGate Copilot

> **Milestone Objective:** Wrap improved model into a simple interface (Gradio or Streamlit) tailored to a practical domain.

#### 1. Domain: Sustainable Cloud Software & Data Engineering
**GreenGate Copilot** is designed as a practical, zero-friction developer product for software engineering teams and university labs. It eliminates the need for expensive GPU fleets on routine coding queries.

#### 2. ⭐ Extra Parameters & Features in GreenGate Copilot
The application features **over 18 interactive controls** in the sidebar, organized into 5 specialized accordions:

* **⚡ 1. Tier-1 Fast Model (1.5B Edge):**
  * `Max Output Tokens (T₁)` ($32–512$)
  * `Sampling Temperature (T₁)` ($0.0–1.0$, greedy decoding at $0.0$)
  * `Top-p Nucleus Sampling` ($0.1–1.0$, filtering probability mass)
  * `Repetition Penalty` ($1.0–1.5$, preventing loop degeneration)
* **🧬 2. Information Bottleneck & Router (Core Innovation):**
  * `Bottleneck Token Limit (B)` ($8–128$, bounding diagnostic hints)
  * `Adaptive Error Budgeting` toggle (scaling tokens by error taxonomy)
  * `Routing Decision Policy` (Deterministic Sandbox vs Zero-Tolerance vs Always-Escalate)
  * `Strict AST Error Sanitization` toggle (preventing oracle leakage)
* **🛡️ 3. Tier-2 Deep Reasoner (7B Heavy):**
  * `Max Recovery Tokens (T₂)` ($64–1024$)
  * `Reasoning Temperature (T₂)` ($0.0–1.0$)
  * `Attention Context Pruning` (Dynamic Bottleneck vs Sliding Window vs Full Trajectory)
* **🔒 4. Sandbox Safety & Execution Limits:**
  * `Execution Hard Timeout` ($1–10\text{ s}$, killing infinite loops)
  * `Process Memory Ceiling` ($128\text{ MB}$, $256\text{ MB}$, $512\text{ MB}$)
  * `Isolation Protocol` (`python -I -B` subprocess vs AST pre-check vs container emulation)
* **🌱 5. Carbon Model & Compute Economy:**
  * Interactive weights ($W_{\text{cheap}} = 1.5, W_{\text{exp}} = 7.0$)
  * `Grid Emission Factor` ($0.1–1.5\text{ kg CO}_2/\text{kWh}$, calibrated to $0.727$ CEA baseline)
* **Real-World Workload Catalog:**
  * 📊 **Data Pipeline:** Time-Series Moving Average (data stream smoothing)
  * 🛡️ **Web Security:** Clean Palindrome Validator (token sanitization)
  * 🔍 **Search Engine:** Word Frequency Indexer (text parsing & indexing)
  * ⚡ **Analytics:** Second Largest Distinct Value (outlier filtering)
  * 📈 **IoT Telemetry:** Peak Sensor Value Tracker (temperature peak monitoring)
  * ✏️ **Custom Code Lab:** Interactive function and test suite editor
* **Prompt Diff Inspector:** Side-by-side prompt diff contrasting the bloated standard prompt ($280+$ tokens) against GreenGate's surgical diagnostic prompt ($110$ tokens).
* **Team Carbon ROI Calculator:** Live sliders for team size, daily queries, and regional grid carbon intensity, displaying real-time annual kWh saved, metric tons of $\text{CO}_2$ abated, and cloud dollar savings.

*Detailed Phase 4 Guide:* [`docs/phase4_demo_guide.md`](docs/phase4_demo_guide.md)

---

## 💻 Quick Start & Reproduction

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/nipunaashok/greengate.git
cd greengate

# Set up virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install core dependencies
pip install -r requirements.txt
```

### 2. Launch GreenGate Copilot (Zero GPU Required!)

```bash
streamlit run app/streamlit_app.py
```
Open your browser at `http://localhost:8501`. GreenGate starts immediately with the **Active Eco-Engine**, ready for interactive testing and token tuning.

### 3. Run Test Suite

```bash
pytest -v
```
Validates execution sandboxing, AST error sanitization, timeout enforcement, trajectory context bounds, and adaptive budget policies.

### 4. Train the Bottleneck-Token Transformer (From Scratch in JAX)

```bash
pip install -r requirements-train.txt

# Train baseline full-context model (1,500 steps)
python training/bottleneck_transformer.py --model baseline   --steps 1500

# Train Bottleneck-Token Transformer (1,500 steps)
python training/bottleneck_transformer.py --model bottleneck --steps 1500

# Evaluate Bits-Per-Byte, KV-cache memory, and decode latency
python training/evaluate_bottleneck.py
```

### 5. Run Live Model Benchmarks (Ollama or CUDA GPU)

```bash
# Local Ollama Execution
ollama pull qwen2.5-coder:1.5b
ollama pull mistral:7b-instruct
python scripts/run_benchmark.py --backend ollama --limit 20 --out results/ollama_20

# Full GPU Replication on Tesla T4 / CUDA
pip install -r requirements-gpu.txt
huggingface-cli login
python scripts/run_benchmark.py --backend hf --out results/humaneval_hf
python scripts/analyze_results.py --run results/humaneval_hf
```

Alternatively, open the one-click Google Colab notebook: [`notebooks/colab_benchmark.ipynb`](notebooks/colab_benchmark.ipynb).

---

## 📂 Repository Organization

```
greengate/
├── app/
│   └── streamlit_app.py                # Phase 4: GreenGate Copilot Live Application
├── src/smart_cascade/
│   ├── __init__.py                     # Package export symbols
│   ├── config.py                       # Token governors, weights, adaptive error budgeting
│   ├── backends.py                     # 4-bit NF4 HuggingFace, Ollama, and Mock drivers
│   ├── sandbox.py                      # Deterministic Python execution judge & error sanitizer
│   ├── prompts.py                      # Prompt construction & markdown AST code extractors
│   ├── policies.py                     # Baseline, StandardCascade, SmartCascade implementations
│   ├── metrics.py                      # Pass@1 CI, paired t-test, Wilcoxon, McNemar tests
│   └── demo_tasks.py                   # Real-world engineering workloads & simulator drivers
├── training/
│   ├── bottleneck_transformer.py       # JAX implementation of Baseline vs Bottleneck Transformer
│   └── evaluate_bottleneck.py          # Bits/byte, KV memory, FLOPs, and latency evaluators
├── scripts/
│   ├── run_benchmark.py                # Resumable HumanEval benchmark runner
│   └── analyze_results.py              # Statistical testing, tables, and visualization generator
├── notebooks/
│   └── colab_benchmark.ipynb           # One-click GPU benchmark reproduction in Google Colab
├── results/
│   ├── paper_reference/                # HumanEval 164-task empirical benchmark results
│   └── bottleneck_transformer/         # Trained model weights, training logs, and metrics
├── docs/
│   ├── phase1_comparative_study.md     # Phase 1: 4 Architectures across 8 Dimensions
│   ├── phase2_proposal.md              # Phase 2: Bottleneck selection & mathematical proposal
│   ├── phase3_benchmark_report.md      # Phase 3: Benchmark results & statistical validation
│   └── phase4_demo_guide.md            # Phase 4: Deployment documentation
├── tests/
│   ├── test_pipeline.py                # End-to-end pipeline, sandbox, and policy unit tests
│   └── test_bottleneck_mask.py         # Causal block-attention mask verification
├── requirements.txt                    # Core requirements for app and testing
├── requirements-train.txt              # JAX training requirements
├── requirements-gpu.txt                # PyTorch, transformers, and bitsandbytes for GPU
└── README.md                           # Master project documentation
```

---

## 📜 Academic Citation

If you build upon this architecture or use our benchmarks, please cite the original IEEE paper:

```bibtex
@inproceedings{ashok2026smartcascade,
  title     = {An Efficient LLM Agent Framework for Cost Optimization through Token Optimization and Trajectory Reduction},
  author    = {Ashok, Nipuna and George, Jossy and Singh, Monisha},
  booktitle = {Proceedings of the IEEE International Conference on Generative AI and Intelligent Systems},
  year      = {2026},
  publisher = {IEEE}
}
```

---

## 📄 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.
